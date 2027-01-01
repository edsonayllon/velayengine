#!/usr/bin/env python3
"""The image worker with a stand-in for the model: no GPU, no network.

    python3 workers/image/test_worker.py
"""

import base64
import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import worker

PNG = b"\x89PNG fake"


def call(url, body=None, key=None):
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    data = json.dumps(body).encode() if body is not None else None
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=10) as res:
            return res.status, res.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


class Worker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        worker.Handler.log_message = lambda *_: None
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), worker.Handler)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        self.seen = []
        worker.JOBS.clear()
        worker.READY.clear()
        worker.STATE.update(key="", error=None, generate=None)

    def model(self, job):
        self.seen.append(job)
        if job["prompt"] == "boom":
            raise RuntimeError("out of memory")
        return PNG

    def load(self):
        worker.start_loading("models", lambda *_: self.model)

    def submit(self, body, key=None):
        code, res = call(f"{self.url}/v1/text_to_image", body, key)
        return code, json.loads(res)

    def wait(self, job, key=None):
        for _ in range(500):
            status = json.loads(call(f"{self.url}/v1/jobs/{job}", key=key)[1])
            if status["status"] != "pending":
                return status
            time.sleep(0.01)
        self.fail("the job never finished")

    def test_a_job_taken_while_the_model_loads_is_drawn_when_it_is_up(self):
        refs = [{"mime_type": "image/png", "data": base64.b64encode(b"ref").decode()}]
        code, res = self.submit({"prompt": "a lion", "aspect_ratio": "16:9", "seed": 7, "reference_images": refs})
        self.assertEqual(code, 200, res)
        url = f"{self.url}/v1/jobs/{res['job_id']}"
        self.assertEqual(json.loads(call(url)[1])["status"], "pending")
        self.assertEqual(call(f"{url}/image.png")[0], 409)
        self.assertFalse(json.loads(call(f"{self.url}/health")[1])["ready"])
        self.load()
        status = self.wait(res["job_id"])
        self.assertEqual(status["status"], "done", status)
        self.assertIn("seconds", status)
        self.assertEqual(call(f"{url}/image.png"), (200, PNG))
        job = self.seen[0]
        self.assertEqual((job["width"], job["height"]), (1360, 768))
        self.assertEqual((job["seed"], job["steps"], job["references"]), (7, 4, [b"ref"]))

    def test_sizes(self):
        self.assertEqual(worker.size({}), (880, 1184))
        self.assertEqual(worker.size({"aspect_ratio": "1:1"}), (1024, 1024))
        self.assertEqual(worker.size({"width": 1000, "height": 512}), (992, 512))

    def test_bad_requests_say_what_is_wrong(self):
        for body, why in [
            ({}, "prompt"),
            ([], "object"),
            ({"prompt": "x", "aspect_ratio": "wide"}, "aspect_ratio"),
            ({"prompt": "x", "aspect_ratio": "9:0"}, "aspect_ratio"),
            ({"prompt": "x", "aspect_ratio": "nan:1"}, "aspect_ratio"),
            ({"prompt": "x", "width": 9000}, "width"),
            ({"prompt": "x", "width": 2048, "height": 2048, "reference_images": [{"data": "QQ=="}]}, "2 megapixels"),
            ({"prompt": "x", "seed": "7"}, "seed"),
            ({"prompt": "x", "reference_images": [{"data": "?"}]}, "reference_images"),
            ({"prompt": "x", "reference_images": [{}] * 5}, "at most 4"),
        ]:
            code, res = self.submit(body)
            self.assertEqual(code, 400, body)
            self.assertIn(why, res["error"])
        self.assertEqual(self.seen, [])

    def test_failures_reach_the_caller(self):
        self.load()
        status = self.wait(self.submit({"prompt": "boom"})[1]["job_id"])
        self.assertEqual(status["status"], "failed")
        self.assertIn("out of memory", status["error"])

    def test_a_model_that_does_not_load_fails_the_jobs(self):
        def broken(*_):
            raise OSError("no weights")

        worker.start_loading("models", broken)
        status = self.wait(self.submit({"prompt": "x"})[1]["job_id"])
        self.assertIn("no weights", status["error"])
        self.assertFalse(json.loads(call(f"{self.url}/health")[1])["ok"])

    def test_the_key_guards_everything_but_health(self):
        worker.STATE["key"] = "secret"
        self.load()
        for key in (None, "wrong"):
            self.assertEqual(self.submit({"prompt": "x"}, key)[0], 401)
        job = self.submit({"prompt": "x"}, "secret")[1]["job_id"]
        self.wait(job, "secret")
        self.assertEqual(call(f"{self.url}/v1/jobs/{job}")[0], 401)
        self.assertEqual(call(f"{self.url}/v1/jobs/{job}/image.png")[0], 401)
        self.assertEqual(call(f"{self.url}/health")[0], 200)

    def test_a_refused_upload_still_gets_its_answer(self):
        worker.STATE["key"] = "secret"
        for key, code in ((None, 401), ("secret", 413)):
            size = 20 << 20 if code == 401 else worker.MAX_BODY + 1
            headers = {"Authorization": f"Bearer {key}"}
            request = urllib.request.Request(f"{self.url}/v1/text_to_image", data=b"x" * size, headers=headers)
            with self.assertRaises(urllib.error.HTTPError) as refused:
                urllib.request.urlopen(request, timeout=10)
            self.assertEqual(refused.exception.code, code)

    def test_old_pictures_are_forgotten(self):
        self.load()
        jobs = [self.submit({"prompt": "x"})[1]["job_id"] for _ in range(worker.KEEP + 3)]
        for _ in range(500):
            with worker.LOCK:
                if len(worker.JOBS) == worker.KEEP and all(j["status"] == "done" for j in worker.JOBS.values()):
                    break
            time.sleep(0.01)
        self.assertEqual(len(worker.JOBS), worker.KEEP)
        self.assertTrue(set(worker.JOBS) < set(jobs))


if __name__ == "__main__":
    unittest.main()
