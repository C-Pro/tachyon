"""Protocol and scoring tests for the real-model runner.

The HTTP server here is a fixture: it proves the runner speaks the harness
protocol and computes its scores, not that a model is good. The harness gate
stays false because the fixture backend has no checkpoint hash.

Run: python3 -m unittest discover -s harness/quality/tests -p 'test_*.py' -v
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "runner.py"
EXPECTED_KLD = (0.005299302557107904, 0.0019609550614103684)


def _answer(prompt: str) -> str:
    match = re.search(r"Question: What is the secret code for ([A-Z]+)\?", prompt)
    if match:
        found = re.search(rf"The secret code for {match.group(1)} is ([A-Z]+)\.", prompt)
        return found.group(1) if found else "UNKNOWN"
    match = re.search(r"Question: List both secret codes for ([A-Z]+)\.", prompt)
    if match:
        found = re.search(
            rf"The secret codes for {match.group(1)} are ([A-Z]+) and ([A-Z]+)\.",
            prompt,
        )
        return " and ".join(found.groups()) if found else "UNKNOWN"
    if "final value of x4" in prompt:
        found = re.search(r"x0 = ([A-Z]+)\.", prompt)
        return found.group(1) if found else "UNKNOWN"
    match = re.search(r"the ([a-z]+) observatory completed", prompt)
    if match:
        found = re.search(rf"observatory was completed in (\d{{4}})\.", prompt)
        return found.group(1) if found else "UNKNOWN"
    return "#### 42"


class FakeModel(BaseHTTPRequestHandler):
    role = "candidate"

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path.endswith("/v1/models"):
            body = {"data": [{"id": "fixture-model"}]}
        else:
            body = {"ok": True}
        self._json(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length))
        if payload.get("stream"):
            self._stream(payload)
            return
        if "logprobs" in payload:
            self._logprobs(payload)
            return
        self._json({
            "choices": [{"index": 0, "text": _answer(payload.get("prompt", ""))}],
            "usage": {"prompt_tokens": 32, "completion_tokens": 3},
        })

    def _json(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _logprobs(self, payload):
        positions = int(payload.get("max_tokens", 1))
        if self.role == "reference":
            maps = [
                {"A": -0.1, "B": -2.0, "C": -3.0},
                {"A": -0.3, "B": -1.4, "C": -3.0},
            ]
        else:
            maps = [
                {"A": -0.2, "B": -1.8, "C": -3.0},
                {"A": -0.25, "B": -1.5, "C": -3.0},
            ]
        body = {
            "choices": [{
                "index": 0,
                "text": "AA",
                "logprobs": {
                    "tokens": ["A"] * positions,
                    "token_logprobs": [-0.1] * positions,
                    "top_logprobs": [maps[i % 2] for i in range(positions)],
                    "text_offset": [0] * positions,
                },
            }],
            "usage": {"prompt_tokens": 4096, "completion_tokens": positions},
        }
        self._json(body)

    def _stream(self, payload):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for index in range(int(payload.get("max_tokens", 1))):
            frame = {
                "choices": [{"index": 0, "delta": {"content": f"t{index}"}}],
            }
            self.wfile.write(f"data: {json.dumps(frame)}\n\n".encode())
            self.wfile.flush()
        usage = {"choices": [], "usage": {"completion_tokens": int(payload.get("max_tokens", 1))}}
        self.wfile.write(f"data: {json.dumps(usage)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def _serve(role: str) -> ThreadingHTTPServer:
    handler = type(f"Fake{role}", (FakeModel,), {"role": role})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


class RunnerProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = _serve("reference")
        cls.candidate = _serve("candidate")

    @classmethod
    def tearDownClass(cls):
        cls.reference.shutdown()
        cls.candidate.shutdown()

    def _start(self, *extra):
        env = os.environ.copy()
        env.pop("TACHYON_RUN_QWEN4", None)
        return subprocess.Popen(
            [sys.executable, str(RUNNER),
             "--base-url", f"http://127.0.0.1:{self.candidate.server_port}",
             "--reference-url", f"http://127.0.0.1:{self.reference.server_port}",
             "--backend", "fixture", *extra],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, env=env,
        )

    def _call(self, proc, message):
        proc.stdin.write(json.dumps(message) + "\n")
        proc.stdin.flush()
        return json.loads(proc.stdout.readline())

    def test_kld_ruler_task_and_hello(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "gsm8k.jsonl"
            data.write_text("\n".join([
                json.dumps({"prompt": "one plus one", "answer": "#### 2"}),
                json.dumps({"prompt": "six times seven", "answer": "#### 42"}),
            ]) + "\n")
            proc = self._start("--task-data", tmp)
            try:
                ready = self._call(proc, {"type": "hello", "id": 1,
                                          "protocol": "tachyon-quality/1"})
                self.assertEqual(ready["type"], "ready")
                self.assertEqual(ready["model"], "fixture-model")
                self.assertEqual(ready["backend"], "fixture")
                self.assertIsNone(ready["model_sha256"])

                kld = self._call(proc, {"type": "kld", "id": 2,
                                        "context_tokens": 4096, "samples": 2,
                                        "seed": 1234, "stream": "kld:4096"})
                self.assertEqual(kld["type"], "kld")
                self.assertEqual(len(kld["samples"]), 2)
                for got, want in zip(kld["samples"], EXPECTED_KLD):
                    self.assertAlmostEqual(got, want, places=9)

                ruler = self._call(proc, {"type": "ruler", "id": 3,
                                          "context_tokens": 4096,
                                          "tasks": ["niah_single_1", "vt"],
                                          "n": 2, "seed": 1234})
                self.assertEqual(ruler["type"], "ruler")
                self.assertEqual(ruler["scores"], {"niah_single_1": 1.0,
                                                   "vt": 1.0})

                task = self._call(proc, {"type": "task", "id": 4,
                                         "task": "gsm8k", "n": 1, "shots": 1,
                                         "seed": 1234})
                self.assertEqual(task["type"], "task")
                self.assertEqual(task["n"], 1)
                self.assertEqual(task["correct"], 1)
                self.assertEqual(task["score"], 1.0)

                bye = self._call(proc, {"type": "shutdown", "id": 5})
                self.assertEqual(bye["type"], "bye")
            finally:
                proc.stdin.close()
                proc.wait(timeout=30)
                proc.stdout.close()
                proc.stderr.close()

    def test_kld_needs_reference(self):
        env = os.environ.copy()
        env.pop("TACHYON_RUN_QWEN4", None)
        proc = subprocess.Popen(
            [sys.executable, str(RUNNER),
             "--base-url", f"http://127.0.0.1:{self.candidate.server_port}"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, env=env,
        )
        try:
            self._call(proc, {"type": "hello", "id": 1,
                              "protocol": "tachyon-quality/1"})
            reply = self._call(proc, {"type": "kld", "id": 2,
                                      "context_tokens": 1024, "samples": 2,
                                      "seed": 1})
            self.assertEqual(reply["type"], "error")
            self.assertIn("reference-url", reply["message"])
        finally:
            proc.stdin.close()
            proc.wait(timeout=30)
            proc.stdout.close()

    def test_soak_emits_buckets(self):
        proc = self._start()
        try:
            ready = self._call(proc, {"type": "hello", "id": 1,
                                      "protocol": "tachyon-soak/1"})
            self.assertEqual(ready["type"], "ready")
            proc.stdin.write(json.dumps({
                "type": "soak", "id": 2, "duration_s": 0.3, "warmup_s": 0.0,
                "bucket_s": 0.1, "concurrency": 2, "workload": "queue_batched",
                "max_tokens": 4, "prompt_tokens": 8, "prompt": "hello",
                "temperature": 0.0, "seed": 7,
            }) + "\n")
            proc.stdin.flush()
            buckets = []
            while True:
                message = json.loads(proc.stdout.readline())
                if message["type"] == "done":
                    break
                self.assertEqual(message["type"], "bucket")
                self.assertGreater(message["generated_tokens"], 0)
                self.assertLessEqual(message["itl_ms"]["p50"],
                                     message["itl_ms"]["p95"])
                self.assertLessEqual(message["itl_ms"]["p95"],
                                     message["itl_ms"]["p99"])
                buckets.append(message)
            self.assertEqual(len(buckets), 3)
        finally:
            proc.stdin.close()
            proc.wait(timeout=30)
            proc.stdout.close()
            proc.stderr.close()


if __name__ == "__main__":
    unittest.main()
