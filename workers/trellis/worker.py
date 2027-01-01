#!/usr/bin/env python3
"""The Velay TRELLIS worker: image -> textured 3D model, over the small contract the engine's
`trellis` provider speaks (crates/velay_forge/src/provider.rs).

    POST /v1/image_to_3d   {image_base64, ext, resolution?, seed?, decimation_target?, texture_size?, fov?}
                           -> {job_id}
    GET  /v1/jobs/<id>     -> {status: pending|done|failed, progress, error?}
    GET  /v1/jobs/<id>/model.glb

Two backends make the model:

`--backend space` (the default) runs TRELLIS.2 on Microsoft's demo
(huggingface.co/spaces/microsoft/TRELLIS.2), with the Hugging Face token the engine sends as its
bearer key. It is for building and testing only: it is rate limited, and the demo's pipeline
uses NVIDIA's nvdiffrast and nvdiffrec, and BRIA's RMBG-2.0 to cut out the background, whose
licences are non-commercial.

`--backend comfy` runs it on a GPU of our own, through a ComfyUI server (0.34 or later) on the
same machine. TRELLIS.2's code and weights are MIT, and ComfyUI's built-in TRELLIS.2 nodes
replace the NVIDIA libraries. With the graph beside this file nothing in this path is
non-commercial (`modal_app.py` lists each model's licence). `--workflow` is the
image-to-3D graph saved from ComfyUI in API format (Workflow > Export (API)); the worker puts
the uploaded image in its `LoadImage` node, sets any `seed`, `decimation_target` (ComfyUI's
`target_face_count`), `texture_size` and `fov` inputs the request names, and returns the first
.glb the graph saves. `fov` is how many degrees wide the lens sees across the object itself, once
the picture is cropped to it (the space backend ignores it). The request's `resolution` is left to
the graph: there the name belongs to several unrelated inputs (voxel grid, remesh, bakes), each with
its own range. On a rented GPU, bind it to the network and give it a key the engine must send:

    VELAY_WORKER_KEY=... python3 workers/trellis/worker.py --backend comfy \\
        --workflow trellis2_api.json --bind 0.0.0.0

and point the engine at it with VELAY_TRELLIS_URL and the same key as its `trellis` key.

    python3 -m venv .venv && .venv/bin/pip install -r workers/trellis/requirements.txt
    .venv/bin/python workers/trellis/worker.py [--port 8765]

(The comfy backend needs nothing beyond Python.) By default it listens on 127.0.0.1 only. It
keeps finished models in a temp folder until it exits.
"""

import argparse
import base64
import copy
import hmac
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SPACE = "microsoft/TRELLIS.2"
JOBS = {}
LOCK = threading.Lock()
WORK = tempfile.mkdtemp(prefix="velay_trellis_")

# Set by main(). "key": the bearer key callers must send ("" = anyone who can connect).
CONFIG = {
    "backend": "space",
    "comfy_url": "http://127.0.0.1:8188",
    "workflow": None,
    "key": "",
    "timeout": 900.0,
    "poll": 1.0,
}

# Request fields copied into the graph, each with the node inputs that take its value.
# Not `resolution`: in a TRELLIS.2 graph that name is on unrelated inputs with their own ranges.
GRAPH_PARAMS = {
    "seed": ("seed",),
    "decimation_target": ("decimation_target", "target_face_count"),
    "texture_size": ("texture_size",),
    "fov": ("camera_angle_x",),
}


def update(job_id, **kw):
    with LOCK:
        JOBS[job_id].update(kw)


def run_space_job(job_id, token, image_path, p):
    """One generation on the demo Space: prepare the image, generate, export a GLB."""
    from gradio_client import Client, handle_file  # imported here so --help works without it

    client = Client(SPACE, token=token or None, verbose=False)
    client.predict(api_name="/start_session")
    update(job_id, progress=0.1)
    prepared = client.predict(handle_file(image_path), api_name="/preprocess_image")
    update(job_id, progress=0.2)
    client.predict(handle_file(prepared), int(p.get("seed", 0)), str(p.get("resolution", 1024)), api_name="/image_to_3d")
    update(job_id, progress=0.7)
    glb, download = client.predict(
        int(p.get("decimation_target", 300000)), int(p.get("texture_size", 2048)), api_name="/extract_glb"
    )
    out = os.path.join(WORK, f"{job_id}.glb")
    shutil.copy(download or glb, out)
    return out


def comfy(method, path, body=None, headers=None):
    """One request to the ComfyUI server; returns the response bytes."""
    req = urllib.request.Request(CONFIG["comfy_url"] + path, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=60) as res:
            return res.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"ComfyUI {method} {path}: {e.code} {e.read()[:400].decode(errors='replace')}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"no ComfyUI server at {CONFIG['comfy_url']}: {e.reason}") from e


def comfy_upload(image_path):
    """Uploads the reference image; returns the name ComfyUI stored it under."""
    boundary = uuid.uuid4().hex
    name = os.path.basename(image_path)
    with open(image_path, "rb") as f:
        data = f.read()
    body = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\n"
    ).encode()
    body += data
    body += f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n--{boundary}--\r\n'.encode()
    res = json.loads(comfy("POST", "/upload/image", body, {"Content-Type": f"multipart/form-data; boundary={boundary}"}))
    stored = res["name"]
    return f"{res['subfolder']}/{stored}" if res.get("subfolder") else stored


def set_input(graph, inputs, name, value):
    """Writes `value` into a node input.

    A list is a link to another node's output, and stays, unless it leads to a primitive: a bare
    number that several inputs share. Then only this input gets `value`, along with the
    `UnwrapMesh` that packs the UVs for the same texture; anything else that reads the primitive
    keeps its number."""
    link = inputs[name]
    if not isinstance(link, list):
        inputs[name] = type(link)(value) if isinstance(link, (int, float, str)) else value
        return
    source = graph.get(str(link[0]), {})
    if not source.get("class_type", "").startswith("Primitive"):
        return
    old = source["inputs"].get("value")
    value = type(old)(value) if isinstance(old, (int, float, str)) else value
    inputs[name] = value
    if name == "texture_size":
        for node in graph.values():
            if node.get("class_type") == "UnwrapMesh" and node["inputs"].get("resolution") == link:
                node["inputs"]["resolution"] = value


def build_graph(workflow, image_name, p):
    """The workflow with this request's image and settings written into it."""
    graph = copy.deepcopy(workflow)
    loaders = [n for n in graph.values() if isinstance(n, dict) and n.get("class_type") == "LoadImage"]
    if len(loaders) != 1:
        raise RuntimeError(f"the workflow needs exactly one LoadImage node for the reference image; it has {len(loaders)}")
    loaders[0]["inputs"]["image"] = image_name
    for node in graph.values():
        inputs = node.get("inputs", {}) if isinstance(node, dict) else {}
        for key, names in GRAPH_PARAMS.items():
            for name in names:
                if key in p and name in inputs:
                    set_input(graph, inputs, name, p[key])
    return graph


def saved_glb(outputs):
    """The first .glb a finished prompt saved, as ComfyUI's {filename, subfolder, type}.

    Preview nodes report .glb files too, in ComfyUI's temp folder: a saved one (type "output")
    wins over those whatever the node order."""
    found = []

    def walk(v):
        if isinstance(v, dict):
            if str(v.get("filename", "")).lower().endswith(".glb"):
                found.append(v)
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)

    for node_id in sorted(outputs):
        walk(outputs[node_id])
    found.sort(key=lambda v: v.get("type", "output") != "output")  # stable: saved files first
    return found[0] if found else None


def run_comfy_job(job_id, _token, image_path, p):
    """One generation on our own GPU: upload the image, queue the graph, fetch the GLB it saves."""
    image_name = comfy_upload(image_path)
    graph = build_graph(CONFIG["workflow"], image_name, p)
    update(job_id, progress=0.1)
    body = json.dumps({"prompt": graph, "client_id": f"velay-{job_id}"}).encode()
    queued = json.loads(comfy("POST", "/prompt", body, {"Content-Type": "application/json"}))
    prompt_id = queued["prompt_id"]
    deadline = time.time() + CONFIG["timeout"]
    progress = 0.1
    while True:
        entry = json.loads(comfy("GET", f"/history/{prompt_id}")).get(prompt_id)
        if entry:
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(f"the ComfyUI graph failed: {json.dumps(status.get('messages', []))[:600]}")
            if status.get("completed", True):
                break
        if time.time() > deadline:
            raise RuntimeError(f"no model after {CONFIG['timeout']:.0f} s")
        # ComfyUI reports no fraction over HTTP, so creep toward done while it works.
        progress = min(0.9, progress + 0.02)
        update(job_id, progress=progress)
        time.sleep(CONFIG["poll"])
    glb = saved_glb(entry.get("outputs", {}))
    if not glb:
        raise RuntimeError("the workflow finished without saving a .glb: it needs a node that saves the mesh as GLB")
    query = urllib.parse.urlencode(
        {"filename": glb["filename"], "subfolder": glb.get("subfolder", ""), "type": glb.get("type", "output")}
    )
    out = os.path.join(WORK, f"{job_id}.glb")
    with open(out, "wb") as f:
        f.write(comfy("GET", f"/view?{query}"))
    return out


BACKENDS = {"space": run_space_job, "comfy": run_comfy_job}


def run_job(job_id, token, image_path, p):
    try:
        started = time.time()
        out = BACKENDS[CONFIG["backend"]](job_id, token, image_path, p)
        # Seconds of work per model: what a rented GPU's price is multiplied by.
        update(job_id, status="done", progress=1.0, path=out, seconds=round(time.time() - started, 1))
    except Exception as e:  # report it to the engine instead of dying with the thread
        traceback.print_exc()
        update(job_id, status="failed", error=f"{type(e).__name__}: {e}")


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

    def _allowed(self):
        """Whether the caller sent the worker's key (when it has one)."""
        if not CONFIG["key"] or hmac.compare_digest(self._token(), CONFIG["key"]):
            return True
        self._json(401, {"error": "wrong or missing key: send the worker's key as a bearer token"})
        return False

    def do_POST(self):
        if self.path != "/v1/image_to_3d":
            return self._json(404, {"error": f"no route {self.path}"})
        try:
            p = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            image = base64.b64decode(p["image_base64"])
        except (ValueError, KeyError) as e:
            return self._json(400, {"error": f"expected JSON with image_base64: {e}"})
        if not self._allowed():
            return None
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
        if self.path == "/health":
            return self._json(200, {"ok": True, "backend": CONFIG["backend"]})
        parts = self.path.strip("/").split("/")
        if len(parts) >= 3 and parts[:2] == ["v1", "jobs"]:
            if not self._allowed():
                return None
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
            return self._json(200, {k: job[k] for k in ("status", "progress", "error", "seconds") if k in job})
        return self._json(404, {"error": f"no route {self.path}"})

    def log_message(self, fmt, *args):
        sys.stderr.write("trellis-worker: " + fmt % args + "\n")


def configure(args):
    """Checks the arguments and fills CONFIG; exits with a message an operator can act on."""
    CONFIG.update(backend=args.backend, comfy_url=args.comfy_url.rstrip("/"), timeout=args.timeout)
    CONFIG["key"] = os.environ.get("VELAY_WORKER_KEY", "")
    if args.backend == "comfy":
        if not args.workflow:
            sys.exit("--backend comfy needs --workflow: the image-to-3D graph saved from ComfyUI in API format")
        with open(args.workflow) as f:
            CONFIG["workflow"] = json.load(f)
        if "nodes" in CONFIG["workflow"]:
            sys.exit(f"{args.workflow} is ComfyUI's editor format; save it with Workflow > Export (API)")
    if args.bind not in ("127.0.0.1", "localhost", "::1") and not CONFIG["key"]:
        sys.exit(f"refusing to listen on {args.bind} without a key: set VELAY_WORKER_KEY")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--bind", default="127.0.0.1", help="address to listen on (a key is required beyond this machine)")
    ap.add_argument("--backend", choices=sorted(BACKENDS), default="space")
    ap.add_argument("--comfy-url", default=CONFIG["comfy_url"], help="the ComfyUI server (comfy backend)")
    ap.add_argument("--workflow", help="image-to-3D graph in ComfyUI's API format (comfy backend)")
    ap.add_argument("--timeout", type=float, default=CONFIG["timeout"], help="seconds before a comfy job fails")
    args = ap.parse_args()
    configure(args)
    server = ThreadingHTTPServer((args.bind, args.port), Handler)
    where = SPACE if args.backend == "space" else CONFIG["comfy_url"]
    print(f"TRELLIS worker on http://{args.bind}:{args.port} (backend: {args.backend}, {where}); models in {WORK}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        shutil.rmtree(WORK, ignore_errors=True)


if __name__ == "__main__":
    main()
