#!/usr/bin/env python3
"""The world worker's geometry, files and calls: no GPU, no models, no network.

    pip install numpy torch && python3 workers/world/test_world.py
"""

import asyncio
import base64
import gzip
import json
import math
import struct
import unittest

import api
import formats
import geometry as geo
import numpy as np
import torch


def room(h, w, half=(4.0, 1.6, 6.0), eye=(0.0, 0.0, 0.0)):
    """A box room seen from `eye`: distance, and a colour that is a function of the wall point."""
    d = geo.directions(h, w)
    e, b = torch.tensor(eye), torch.tensor(half)
    t = torch.where(d > 0, (b - e) / d.clamp(min=1e-9), (-b - e) / d.clamp(max=-1e-9)).amin(-1)
    p = e + d * t[..., None]
    return t, 0.5 + 0.4 * torch.sin(p * 1.5)


class Geometry(unittest.TestCase):
    def test_directions_and_uv_are_inverses_with_forward_in_the_middle(self):
        d = geo.directions(64, 128)
        u, v = geo.to_uv(d)
        self.assertTrue(torch.allclose(u[10], (torch.arange(128) + 0.5) / 128, atol=1e-5))
        self.assertTrue(torch.allclose(v[:, 7], (torch.arange(64) + 0.5) / 64, atol=1e-5))
        self.assertGreater(d[32, 64, 2], 0.99)
        self.assertGreater(d[32, 96, 0], 0.99)  # a quarter turn right
        self.assertGreater(d[63, 0, 1], 0.99)  # down

    def test_look_points_where_it_says(self):
        for yaw, pitch, want in [(0, 0, [0, 0, 1]), (90, 0, [1, 0, 0]), (0, 90, [0, -1, 0])]:
            m = geo.look(yaw, pitch)
            self.assertTrue(torch.allclose(m[:, 2], torch.tensor(want, dtype=torch.float32), atol=1e-6))
            self.assertAlmostEqual(float(torch.det(m)), 1.0, places=5)

    def test_turn_brings_an_azimuth_to_the_middle(self):
        pano = geo.directions(64, 128)
        self.assertGreater(geo.turn(pano, 90)[32, 64, 0], 0.99)
        self.assertTrue(torch.equal(geo.turn(geo.turn(pano, 90), -90), pano))

    def test_views_merge_into_the_rooms_true_distances(self):
        true, _ = room(128, 256)
        rays, _ = geo.rays(96, 90)
        depths = []
        for n, (yaw, pitch) in enumerate(geo.VIEWS):
            radial = geo.sample(true[..., None], rays @ geo.look(yaw, pitch).T)[..., 0]
            depths.append(radial / rays.norm(dim=-1) * (1 + 0.15 * math.sin(n * 2.0)))  # each off by its own factor
        got, sky = geo.merge_views(torch.stack(depths), torch.zeros(len(depths), 96, 96), 90, 128, 256)
        ratio = got / true
        ratio = ratio / ratio.median()
        self.assertLess(float((ratio - 1).abs().quantile(0.95)), 0.03)
        self.assertFalse(sky.any())

    def test_the_floor_and_the_open_ways_are_found(self):
        dist, _ = room(128, 256, half=(3.0, 1.6, 12.0))
        none = torch.zeros_like(dist, dtype=torch.bool)
        self.assertAlmostEqual(geo.floor_height(dist, none), 1.6, delta=0.02)
        self.assertIsNone(geo.floor_height(dist, ~none))
        ways = geo.open_ways(dist, 2, 1.6)
        self.assertEqual(sorted(abs(a) for a, _ in ways), [0, 180])  # along the room, not across it
        self.assertAlmostEqual(ways[0][1], 12.0, delta=0.5)

    def test_a_walk_goes_round_a_low_thing_beside_its_middle(self):
        dist, _ = room(128, 256, half=(3.0, 1.6, 12.0))
        d = geo.directions(128, 256)
        # Something knee-high, 4 m ahead and half a metre to the right.
        p = d * (4 / d[..., 2].clamp(min=1e-3))[..., None]
        post = (d[..., 2] > 0) & ((p[..., 0] - 0.5).abs() < 0.3) & (p[..., 1] > 0.9) & (p[..., 1] < 1.6)
        ways = geo.open_ways(torch.where(post, p.norm(dim=-1), dist), 2, 1.6)
        self.assertEqual(abs(ways[0][0]), 180)
        self.assertLess(abs(ways[1][0]), 90)
        self.assertGreater(abs(4 * math.sin(math.radians(ways[1][0])) - 0.5), 0.7)

    def test_a_walk_stops_where_the_ground_does(self):
        dist, _ = room(128, 256, half=(3.0, 1.6, 12.0))
        d = geo.directions(128, 256)
        # Past 2.5 m ahead there is no ground, only something far below.
        gone = (d[..., 2] > 0) & (d[..., 1] > 0) & (d[..., 2] / d[..., 1].clamp(min=1e-4) * 1.6 > 2.5)
        ways = geo.open_ways(torch.where(gone, torch.full_like(dist, 60.0), dist), 2, 1.6)
        self.assertEqual(abs(ways[0][0]), 180)
        self.assertLess(max(room for az, room in ways if abs(az) < 60) if len(ways) > 1 else 0, 4.0)

    def test_warp_shows_the_room_from_where_the_eye_now_is(self):
        dist, pano = room(512, 1024)
        seen, hit, z = geo.warp(pano, dist, [0, 0, 2.0], 128, 256)
        want_z, want = room(128, 256, eye=(0.0, 0.0, 2.0))
        self.assertGreater(float(hit.float().mean()), 0.97)
        self.assertLess(float((z - want_z)[hit].abs().median()), 0.03)
        self.assertLess(float((seen - want)[hit].abs().mean()), 0.03)

    def test_warp_leaves_what_was_hidden_empty(self):
        dist, pano = room(256, 512, half=(8.0, 8.0, 8.0))
        d = geo.directions(256, 512)
        u = torch.atan2(d[..., 0], d[..., 2])
        post = (u.abs() < 0.2) & (d[..., 1].abs() < 0.3)
        dist = torch.where(post, torch.full_like(dist, 2.0), dist)
        _, hit, _ = geo.warp(pano, dist, [1.5, 0, 0], 128, 256)
        self.assertLess(float(hit.float().mean()), 0.99)
        self.assertGreater(float(hit.float().mean()), 0.8)

    def test_match_color_undoes_a_drift(self):
        a = torch.rand(64, 64, 3) * 0.5 + 0.25
        drifted = a * 0.9 + 0.05
        mask = torch.ones(64, 64, dtype=torch.bool)
        self.assertLess(float((geo.match_color(drifted, a, mask) - a).abs().max()), 1e-3)


class Files(unittest.TestCase):
    def test_spz_reads_back(self):
        points = np.array([[1.5, -2.25, 100.0], [-0.5, 0, 0]], np.float32)
        scales = np.full((2, 3), 0.05, np.float32)
        q = np.array([[1, 0, 0, 0], [-0.5, 0.5, 0.5, 0.5]], np.float32)
        raw = gzip.decompress(formats.spz(points, scales, q, np.array([1, 0.5]), np.array([[1, 0.5, 0], [0.2] * 3])))
        self.assertEqual(struct.unpack_from("<III", raw), (0x5053474E, 2, 2))
        self.assertEqual(len(raw), 16 + 2 * (9 + 1 + 3 + 3 + 3))
        fixed = [int.from_bytes(raw[16 + 3 * k : 19 + 3 * k], "little", signed=True) / 4096 for k in range(6)]
        self.assertEqual(fixed, points.flatten().tolist())
        self.assertEqual(list(raw[34:36]), [255, 128])
        rgb = 0.5 + formats.SH_C0 * (np.frombuffer(raw[36:39], np.uint8) / 255 - 0.5) / 0.15
        self.assertTrue(np.allclose(rgb, [1, 0.5, 0], atol=0.01))
        self.assertAlmostEqual(math.exp(raw[42] / 16 - 10), 0.05, delta=0.003)
        # q and -q are one rotation; the file stores the one with w above 0.
        self.assertTrue(np.allclose(np.frombuffer(raw[51:54], np.uint8) / 127.5 - 1, [-0.5] * 3, atol=0.01))
        with self.assertRaises(ValueError):
            formats.spz(points * 1000, scales, q, np.ones(2), np.ones((2, 3)))

    def test_upright_stands_the_world_on_its_ground(self):
        down_and_ahead = np.array([[0, 1.6, 3.0]], np.float32)
        self.assertTrue(np.allclose(formats.upright(down_and_ahead, 1.6), [[0, 0, -3]]))

        def matrix(q):
            w, x, y, z = q
            return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                             [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                             [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])

        q = np.array([0.5, 0.1, -0.7, 0.5])
        q /= np.linalg.norm(q)
        want = np.diag([1, -1, -1]) @ matrix(q)
        self.assertTrue(np.allclose(matrix(formats.upright_rotations(q[None])[0]), want))

    def test_thin_keeps_what_is_seen_most(self):
        points = np.array([[1, 0, 0], [50, 0, 0], [2, 0, 0]], np.float32)
        keep, grow = formats.thin(points, np.full((3, 3), 0.1), np.ones(3), 2)
        self.assertEqual(keep.tolist(), [0, 2])
        self.assertGreater(grow, 1)

    def test_the_collider_is_a_glb(self):
        glb = formats.collider_glb([[0, 0, 0], [1, 0, 0], [0, 0, 1]], [[0, 2, 1]])
        magic, version, size = struct.unpack_from("<III", glb)
        self.assertEqual((magic, version, size), (0x46546C67, 2, len(glb)))
        length = struct.unpack_from("<I", glb, 12)[0]
        doc = json.loads(glb[20 : 20 + length])
        self.assertEqual(doc["accessors"][0]["max"], [1, 0, 1])
        self.assertEqual(doc["buffers"][0]["byteLength"], 3 * 12 + 12)


class FakeJobs:
    def __init__(self):
        self.started = []

    def start(self, params):
        self.started.append(params)
        return "a" * 32

    def status(self, job):
        return {"status": "done", "progress": 1.0, "files": ["world.spz"]} if job == "a" * 32 else None

    def read(self, job, name):
        return b"splats"


class Calls(unittest.TestCase):
    def call(self, method, path, body=b"", key="secret", jobs=None):
        sent = []

        self.read = 0

        async def receive():
            self.read += 1
            return {"type": "http.request", "body": body, "more_body": False}

        async def send(message):
            sent.append(message)

        headers = [(b"authorization", f"Bearer {key}".encode())] if key else []
        scope = {"type": "http", "method": method, "path": path, "headers": headers}
        self.jobs = jobs or FakeJobs()
        asyncio.run(api.app(self.jobs, "secret")(scope, receive, send))
        return sent[0]["status"], sent[1]["body"]

    def test_nothing_starts_without_the_key(self):
        body = json.dumps({"prompt": "a garden"}).encode()
        for key in ("", "wrong"):
            self.assertEqual(self.call("POST", "/v1/worlds", body, key)[0], 401)
            self.assertEqual(self.jobs.started, [])
            self.assertEqual(self.read, 0)  # refused without reading what was sent
        self.assertFalse(api.allowed("", ""))  # a worker with no key set

    def test_a_body_too_large_is_refused_part_way(self):
        most, api.MAX_BODY = api.MAX_BODY, 10
        try:
            self.assertEqual(self.call("POST", "/v1/worlds", b"x" * 11)[0], 413)
        finally:
            api.MAX_BODY = most

    def test_a_world_is_asked_for_followed_and_fetched(self):
        picture = base64.b64encode(b"\xff\xd8\xffphoto").decode()
        body = json.dumps({"prompt": " a garden ", "image_base64": picture, "seed": "7", "junk": 1}).encode()
        code, answer = self.call("POST", "/v1/worlds", body)
        self.assertEqual((code, json.loads(answer)), (200, {"job_id": "a" * 32}))
        self.assertEqual(self.jobs.started, [{"prompt": "a garden", "panorama": False, "image": b"\xff\xd8\xffphoto", "seed": 7}])
        self.assertEqual(json.loads(self.call("GET", "/v1/jobs/" + "a" * 32)[1])["status"], "done")
        self.assertEqual(self.call("GET", "/v1/jobs/" + "a" * 32 + "/world.spz"), (200, b"splats"))

    def test_bad_requests_say_why(self):
        for body, why in [({}, "needs a prompt"), ({"prompt": "x", "paths": 9}, "1..3"), ([], "object"),
                          ({"prompt": "x", "panorama": True}, "no image"), ({"image_base64": "?"}, "base64"), ({"image_base64": "R0lGODlh"}, "PNG, JPEG"),
                          ({"prompt": "x", "seed": float("inf")}, "must be a number")]:
            code, answer = self.call("POST", "/v1/worlds", json.dumps(body).encode())
            self.assertEqual(code, 400)
            self.assertIn(why, json.loads(answer)["error"])
            self.assertEqual(self.jobs.started, [])

    def test_only_a_jobs_own_files_are_served(self):
        job = "/v1/jobs/" + "a" * 32
        for path in (job + "/input", job + "/..", "/v1/jobs/../etc", "/v1/jobs/" + "b" * 32, "/health"):
            self.assertEqual(self.call("GET", path)[0], 404)


if __name__ == "__main__":
    unittest.main()
