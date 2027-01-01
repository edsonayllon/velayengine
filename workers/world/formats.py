"""The files a world is delivered in, as World Labs' Marble names them: `.spz` splats at three
sizes, a collider `.glb` and `_meta.json`. NumPy only.

`upright` turns the worker's OpenCV axes into the engine's: Y up, facing -Z, ground at y = 0."""

import gzip
import json
import struct

import numpy as np

SH_C0 = 0.28209479177387814


def upright(points, floor):
    """Half a turn about x, then up by the eye's height over the floor."""
    return points * np.array([1, -1, -1], np.float32) + np.array([0, floor, 0], np.float32)


def upright_rotations(wxyz):
    """The same half turn, for splat rotations: (0, 1, 0, 0) * q."""
    w, x, y, z = np.moveaxis(wxyz, -1, 0)
    return np.stack([-x, w, -z, y], -1)


def spz(points, scales, wxyz, opacity, rgb):
    """Gaussian splats as `.spz` version 2, without view-dependent colour.

    `scales` are standard deviations in metres, `opacity` and `rgb` are 0..1 as displayed."""
    n = len(points)
    byte = lambda a: np.clip(np.round(a), 0, 255).astype(np.uint8)
    fixed = np.round(np.asarray(points, np.float64) * 4096).astype(np.int64)
    if n and np.abs(fixed).max() >= 1 << 23:
        raise ValueError("a splat lies beyond the 2 km an .spz file can hold")
    fixed = (fixed & 0xFFFFFF).astype("<u4").reshape(-1, 1).view(np.uint8)[:, :3]
    q = wxyz / np.linalg.norm(wxyz, axis=-1, keepdims=True).clip(1e-9)
    q = np.where(q[:, :1] < 0, -q, q)
    body = [
        fixed.tobytes(),
        byte(opacity * 255).tobytes(),
        byte(((rgb - 0.5) / SH_C0 * 0.15 + 0.5) * 255).tobytes(),
        byte((np.log(np.maximum(scales, 1e-9)) + 10) * 16).tobytes(),
        byte((q[:, 1:] + 1) * 127.5).tobytes(),
    ]
    header = struct.pack("<IIIBBBB", 0x5053474E, 2, n, 0, 12, 0, 0)
    return gzip.compress(header + b"".join(body), 6, mtime=0)


def thin(points, scales, opacity, count):
    """Which splats to keep for a smaller file, and how much to grow them to cover for the rest.

    The most visible from the start stay: opaque, large and near."""
    if len(points) <= count:
        return np.arange(len(points)), 1.0
    top = np.sort(scales, -1)[:, 1:]
    seen = opacity * top[:, 0] * top[:, 1] / np.maximum((points**2).sum(-1), 1.0)
    keep = np.sort(np.argsort(-seen, kind="stable")[:count])
    return keep, min((len(points) / count) ** 0.25, 1.6)


def collider_glb(vertices, triangles):
    """A mesh of positions only, which is all a collider needs."""
    v = np.asarray(vertices, "<f4")
    t = np.asarray(triangles, "<u4")
    data = v.tobytes() + t.tobytes()
    doc = {
        "asset": {"version": "2.0", "generator": "Velay world worker"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "collider"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": len(data)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": v.nbytes, "target": 34962},
            {"buffer": 0, "byteOffset": v.nbytes, "byteLength": t.nbytes, "target": 34963},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(v), "type": "VEC3",
             "min": v.min(0).tolist(), "max": v.max(0).tolist()},
            {"bufferView": 1, "componentType": 5125, "count": t.size, "type": "SCALAR"},
        ],
    }
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    size = 12 + 8 + len(text) + 8 + len(data)
    return (struct.pack("<III", 0x46546C67, 2, size) + struct.pack("<II", len(text), 0x4E4F534A) + text
            + struct.pack("<II", len(data), 0x004E4942) + data)
