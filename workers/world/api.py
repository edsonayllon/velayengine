"""The world worker's calls, as the engine's `world` provider makes them
(crates/velay_forge/src/provider.rs). A plain ASGI app, so it has no dependencies of its own.

    POST /v1/worlds               {prompt?, image_base64?, ext?, seed?, ...} -> {job_id}
    GET  /v1/jobs/<id>            -> {status: pending|done|failed, progress, step, error?, files?}
    GET  /v1/jobs/<id>/<file>     one of the finished job's `files`

Every call needs the worker's key as a bearer token, and is refused before anything starts, so a
stranger with the address can't rent the GPU. The `jobs` given to `app` does the work:
`start(params) -> id`, `status(id) -> dict or None`, `read(id, name) -> bytes`."""

import asyncio
import base64
import hmac
import json
import re

MAX_BODY = 40 * 1024 * 1024
TYPES = {"glb": "model/gltf-binary", "json": "application/json", "png": "image/png"}
# How the picture files the painter can open begin. Checked here, before a GPU is paid for.
PICTURES = re.compile(rb"\x89PNG\r\n|\xff\xd8\xff|RIFF....WEBP", re.DOTALL)
# What a request may set: (type, lowest, highest).
NUMBERS = {
    "seed": (int, 0, 2**31 - 1),
    "paths": (int, 1, 3),
    "steps": (int, 10, 50),
    "splats": (int, 100_000, 3_000_000),
    "eye_height": (float, 0.2, 50.0),
}


class Refused(Exception):
    """A request the worker won't start, with the reason the agent reads."""


def check(p):
    """The request with only known fields, or `Refused`."""
    if not isinstance(p, dict):
        raise Refused("expected a JSON object")
    out = {"prompt": str(p.get("prompt") or "").strip(), "panorama": bool(p.get("panorama", False))}
    if p.get("image_base64"):
        try:
            out["image"] = base64.b64decode(p["image_base64"], validate=True)
        except (ValueError, TypeError) as e:
            raise Refused(f"image_base64 is not base64: {e}") from e
        if not PICTURES.match(out["image"]):
            raise Refused("the image is not a PNG, JPEG or WebP file")
    if not out["prompt"] and "image" not in out:
        raise Refused("a world needs a prompt, an image, or both")
    if out["panorama"] and "image" not in out:
        raise Refused("panorama: true says the image is a 2:1 panorama, but there is no image")
    for name, (kind, low, high) in NUMBERS.items():
        if p.get(name) is None:
            continue
        try:
            value = kind(p[name])
        except (ValueError, TypeError, OverflowError) as e:
            raise Refused(f"{name} must be a number") from e
        if not low <= value <= high:
            raise Refused(f"{name} must be {low}..{high}, got {value}")
        out[name] = value
    return out


def reply(code, value):
    return code, "application/json", json.dumps(value).encode()


def allowed(key, token):
    return bool(key) and hmac.compare_digest(token.encode(), key.encode())


def answer(jobs, method, path, body):
    """One call, from someone with the key: (status, content type, bytes)."""
    parts = path.strip("/").split("/")
    if method == "POST" and parts == ["v1", "worlds"]:
        try:
            return reply(200, {"job_id": jobs.start(check(json.loads(body)))})
        except (Refused, ValueError) as e:
            return reply(400, {"error": str(e)})
    if method == "GET" and len(parts) in (3, 4) and parts[:2] == ["v1", "jobs"]:
        job = jobs.status(parts[2]) if re.fullmatch(r"[0-9a-f]{32}", parts[2]) else None
        if job is None:
            return reply(404, {"error": "no such job; finished worlds are kept for a week"})
        if len(parts) == 3:
            return reply(200, job)
        if parts[3] not in job.get("files", []):
            return reply(404, {"error": f"the job has no file {parts[3]!r} (status: {job['status']})"})
        return 200, TYPES.get(parts[3].rsplit(".", 1)[-1], "application/octet-stream"), jobs.read(parts[2], parts[3])
    return reply(404, {"error": f"no route {method} {path}"})


def app(jobs, key):
    async def asgi(scope, receive, send):
        if scope["type"] != "http":
            return
        auth = dict(scope["headers"]).get(b"authorization", b"").decode("latin-1")
        # Before the body is read, so a stranger can't fill the worker's memory with one.
        known = allowed(key, auth[7:] if auth.startswith("Bearer ") else "")
        body, more = bytearray(), known
        while more and len(body) <= MAX_BODY:
            message = await receive()
            body += message.get("body", b"")
            more = message.get("more_body", False)
        if not known:
            result = reply(401, {"error": "wrong or missing key: send the worker's key as a bearer token"})
        elif len(body) > MAX_BODY:
            result = reply(413, {"error": "the image is too large (30 MB at most)"})
        else:
            result = await asyncio.to_thread(answer, jobs, scope["method"], scope["path"], bytes(body))
        code, kind, data = result
        headers = [(b"content-type", kind.encode()), (b"content-length", str(len(data)).encode())]
        await send({"type": "http.response.start", "status": code, "headers": headers})
        await send({"type": "http.response.body", "body": data})

    return asgi
