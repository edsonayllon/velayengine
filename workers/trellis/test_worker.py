#!/usr/bin/env python3
"""The worker's comfy backend against a stand-in ComfyUI server: no GPU, no network.

    python3 workers/trellis/test_worker.py
"""

import base64
import json
import pathlib
import re
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import worker

GLB = b"glTF\x02\x00\x00\x00fake-model"

# An image-to-3D graph in ComfyUI's API format, as small as one can be.
WORKFLOW = {
    "1": {"class_type": "LoadImage", "inputs": {"image": "placeholder.png"}},
    "2": {"class_type": "Generate", "inputs": {"image": ["1", 0], "seed": 0, "resolution": "1024"}},
    "3": {"class_type": "Decimate", "inputs": {"mesh": ["2", 0], "decimation_target": 300000}},
    "4": {"class_type": "SaveGLB", "inputs": {"mesh": ["3", 0], "filename_prefix": "velay"}},
}


class FakeComfy(BaseHTTPRequestHandler):
    """Answers the four calls the worker makes. `polls_before_done` history reads come back empty."""

    seen = {}
    polls_before_done = 2
    fail = False
    save_glb = True

    def _send(self, body, content_type="application/json"):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        cls = type(self)
        if self.path == "/upload/image":
            cls.seen["upload"] = body
            return self._send(json.dumps({"name": "ref.png", "subfolder": "", "type": "input"}).encode())
        if self.path == "/prompt":
            cls.seen["prompt"] = json.loads(body)
            cls.seen["polls"] = 0
            return self._send(json.dumps({"prompt_id": "p1"}).encode())
        self.send_error(404)

    def do_GET(self):
        cls = type(self)
        if self.path == "/history/p1":
            cls.seen["polls"] += 1
            if cls.seen["polls"] <= cls.polls_before_done:
                return self._send(b"{}")
            if cls.fail:
                status = {"status_str": "error", "completed": False, "messages": [["execution_error", {"exception_message": "out of memory"}]]}
                return self._send(json.dumps({"p1": {"status": status, "outputs": {}}}).encode())
            # A preview node's temp file sorts first; the saved model is the one to return.
            saved = {
                "30": {"3d": [{"filename": "preview3d.glb", "subfolder": "", "type": "temp"}]},
                "4": {"3d": [{"filename": "velay_00001.glb", "subfolder": "mesh", "type": "output"}]},
            }
            entry = {"status": {"status_str": "success", "completed": True}, "outputs": saved if cls.save_glb else {}}
            return self._send(json.dumps({"p1": entry}).encode())
        if self.path.startswith("/view?"):
            cls.seen["view"] = self.path
            return self._send(GLB, "model/gltf-binary")
        self.send_error(404)

    def log_message(self, *_):
        pass


def serve(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def call(url, method="GET", body=None, key=None):
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=10) as res:
            return res.status, res.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


class ComfyBackend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.comfy, comfy_url = serve(FakeComfy)
        worker.CONFIG.update(backend="comfy", comfy_url=comfy_url, workflow=WORKFLOW, key="", timeout=5.0, poll=0.01)
        cls.worker, cls.url = serve(worker.Handler)

    @classmethod
    def tearDownClass(cls):
        cls.comfy.shutdown()
        cls.worker.shutdown()

    def setUp(self):
        FakeComfy.seen = {}
        FakeComfy.fail = False
        FakeComfy.save_glb = True
        worker.CONFIG["key"] = ""

    def generate(self, extra=None, key=None):
        body = {"image_base64": base64.b64encode(b"png-bytes").decode(), "ext": "png", **(extra or {})}
        code, res = call(f"{self.url}/v1/image_to_3d", "POST", body, key)
        self.assertEqual(code, 200, res)
        job = json.loads(res)["job_id"]
        for _ in range(500):
            status = json.loads(call(f"{self.url}/v1/jobs/{job}", key=key)[1])
            if status["status"] != "pending":
                return job, status
            time.sleep(0.01)
        self.fail("the job never finished")

    def test_an_image_becomes_a_glb(self):
        job, status = self.generate({"seed": 7, "resolution": 512, "decimation_target": 40000})
        self.assertEqual(status["status"], "done", status)
        self.assertIn("seconds", status)
        code, model = call(f"{self.url}/v1/jobs/{job}/model.glb")
        self.assertEqual((code, model), (200, GLB))
        # The image was uploaded, and the graph was queued with it and the request's settings.
        self.assertIn(b"png-bytes", FakeComfy.seen["upload"])
        graph = FakeComfy.seen["prompt"]["prompt"]
        self.assertEqual(graph["1"]["inputs"]["image"], "ref.png")
        self.assertEqual(graph["2"]["inputs"]["seed"], 7)
        self.assertEqual(graph["2"]["inputs"]["resolution"], "1024", "resolution is the graph's own")
        self.assertEqual(graph["3"]["inputs"]["decimation_target"], 40000)
        self.assertEqual(graph["2"]["inputs"]["image"], ["1", 0], "links between nodes are left alone")
        self.assertIn("filename=velay_00001.glb", FakeComfy.seen["view"])
        self.assertIn("subfolder=mesh", FakeComfy.seen["view"])
        # The worker's own copy of the graph is untouched for the next request.
        self.assertEqual(WORKFLOW["1"]["inputs"]["image"], "placeholder.png")

    def test_a_failed_graph_is_a_failed_job_with_its_reason(self):
        FakeComfy.fail = True
        _, status = self.generate()
        self.assertEqual(status["status"], "failed")
        self.assertIn("out of memory", status["error"])

    def test_a_graph_that_saves_no_glb_says_so(self):
        FakeComfy.save_glb = False
        _, status = self.generate()
        self.assertEqual(status["status"], "failed")
        self.assertIn("without saving a .glb", status["error"])

    def test_a_worker_with_a_key_refuses_callers_without_it(self):
        worker.CONFIG["key"] = "secret"
        body = {"image_base64": base64.b64encode(b"x").decode()}
        self.assertEqual(call(f"{self.url}/v1/image_to_3d", "POST", body)[0], 401)
        self.assertEqual(call(f"{self.url}/v1/image_to_3d", "POST", body, key="wrong")[0], 401)
        self.assertEqual(call(f"{self.url}/health")[0], 200, "health needs no key")
        job, status = self.generate(key="secret")
        self.assertEqual(status["status"], "done", status)
        self.assertEqual(call(f"{self.url}/v1/jobs/{job}/model.glb")[0], 401)

    def test_the_shipped_graph_takes_the_request_settings(self):
        shipped = json.loads((pathlib.Path(__file__).parent / "trellis2_api.json").read_text())
        graph = worker.build_graph(shipped, "a.png", {"seed": 7, "decimation_target": 40000, "texture_size": 1024})

        def node(kind):
            return [n["inputs"] for n in graph.values() if n["class_type"] == kind]

        self.assertEqual([n["target_face_count"] for n in node("DecimateMesh")], [40000])
        self.assertEqual({n["seed"] for n in node("KSampler")}, {7})
        # One primitive gives both the bake and the unwrap their texture size.
        self.assertEqual([n["texture_size"] for n in node("BakeTextureFromVoxel")], [1024])
        self.assertEqual([n["resolution"] for n in node("UnwrapMesh")], [1024])

    def test_the_shipped_graph_loads_only_the_listed_models(self):
        # Each file in modal_app.py's list had its licence checked; anything else may bar commercial use.
        here = pathlib.Path(__file__).parent
        listed = set(re.findall(r'"[\w-]+/([\w.-]+\.safetensors)"', (here / "modal_app.py").read_text()))
        graph = json.loads((here / "trellis2_api.json").read_text())
        loaded = {v for n in graph.values() for v in n["inputs"].values() if str(v).endswith(".safetensors")}
        self.assertEqual(loaded, listed)
        self.assertFalse([n["class_type"] for n in graph.values() if "MoGe" in n["class_type"]])

    def test_the_shipped_graph_takes_a_camera_angle(self):
        shipped = json.loads((pathlib.Path(__file__).parent / "trellis2_api.json").read_text())

        def angle(p):
            graph = worker.build_graph(shipped, "a.png", p)
            return [n["inputs"]["camera_angle_x"] for n in graph.values() if n["class_type"] == "Pixal3DConditioning"]

        self.assertEqual(angle({}), [49.13], "ComfyUI's own default")
        self.assertEqual(angle({"fov": 21}), [21.0])

    def test_a_shared_number_changes_only_where_it_means_the_setting(self):
        graph = {
            "1": {"class_type": "LoadImage", "inputs": {"image": "x.png"}},
            "2": {"class_type": "PrimitiveInt", "inputs": {"value": 1024}},
            "3": {"class_type": "BakeTextureFromVoxel", "inputs": {"texture_size": ["2", 0]}},
            "4": {"class_type": "RemeshMesh", "inputs": {"resolution": ["2", 0]}},
        }
        built = worker.build_graph(graph, "a.png", {"texture_size": 4096})
        self.assertEqual(built["3"]["inputs"]["texture_size"], 4096)
        self.assertEqual(built["4"]["inputs"]["resolution"], ["2", 0])
        self.assertEqual(built["2"]["inputs"]["value"], 1024, "the remesh grid keeps its own number")

    def test_a_workflow_needs_one_image_loader(self):
        with self.assertRaisesRegex(RuntimeError, "exactly one LoadImage"):
            worker.build_graph({"1": {"class_type": "SaveGLB", "inputs": {}}}, "a.png", {})


if __name__ == "__main__":
    unittest.main()
