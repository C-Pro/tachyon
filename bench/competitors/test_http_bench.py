#!/usr/bin/env python3
"""Self-tests for http_bench.py against a local fake chat-completions server.

    python3 -m unittest discover -s bench/competitors -p 'test_*.py'

The fake server streams a fixed number of text deltas and records every
request body, so the tests exercise the real client, the sweep aggregation
and both output files without a model or a GPU.
"""

import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest

import http_bench as hb

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "http_bench.py")


class FakeServer:
    """Streams `tokens` text deltas per request and records the request bodies."""

    def __init__(self, tokens=4, usage=True, fail=False):
        self.tokens = tokens
        self.usage = usage
        self.fail = fail
        self.bodies = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                outer.bodies.append(body)
                if outer.fail:
                    self.send_response(500)
                    self.send_header("content-type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"error": {"message": "fake failure"}}')
                    return
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                for i in range(outer.tokens):
                    time.sleep(0.002)
                    ev = {"choices": [{"index": 0, "delta": {"content": "tok%d" % i}}]}
                    self.wfile.write(("data: " + json.dumps(ev) + "\n\n").encode())
                final = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
                if outer.usage:
                    final["usage"] = {"prompt_tokens": 7, "completion_tokens": outer.tokens}
                self.wfile.write(("data: " + json.dumps(final) + "\n\n").encode())
                self.wfile.write(b"data: [DONE]\n\n")

            def log_message(self, *args):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self):
        return "http://127.0.0.1:%d/v1" % self.httpd.server_address[1]

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(5)


class BenchCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="http-bench-test-")
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def start_fake(self, **kwargs):
        self.fake = FakeServer(**kwargs)
        self.addCleanup(self.fake.close)

    def run_bench(self, *args):
        cmd = [sys.executable, BENCH, "--base-url", self.fake.url, "--model", "fake",
               "--label", "fake", "--out", self.tmp,
               "--server-pid", str(os.getpid())] + list(args)
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120)

    def load(self, name):
        with open(os.path.join(self.tmp, name)) as f:
            return json.load(f)


class SweepTest(BenchCase):
    def test_sweep_reports_throughput_latency_and_footprint(self):
        self.start_fake()
        r = self.run_bench("--arms", "sweep", "--concurrency", "1,2",
                           "--sweep-reps", "2", "--sweep-tokens", "4")
        self.assertEqual(r.returncode, 0, r.stderr)
        d = self.load("fake.json")
        rows = d["arms"]["sweep"]["rows"]
        # Two levels: one warmup round each, then two measured rounds each.
        self.assertEqual(len(rows), 2 * (1 + 2))
        self.assertEqual(sum(1 for x in rows if x["warmup"]), 2)
        self.assertEqual([s["concurrency"] for s in d["sweep"]["summary"]], [1, 2])
        for s in d["sweep"]["summary"]:
            self.assertEqual(s["rounds"], 2)
            self.assertGreater(s["aggregate_tok_s_median"], 0)
            self.assertLessEqual(s["aggregate_tok_s_min"], s["aggregate_tok_s_median"])
            self.assertGreaterEqual(s["aggregate_tok_s_max"], s["aggregate_tok_s_median"])
            for key in ("ttft_p50_ms", "ttft_p99_ms", "itl_p50_ms", "itl_p99_ms"):
                self.assertIsNotNone(s[key], key)
                self.assertGreater(s[key], 0, key)
            self.assertIsNotNone(s["rss_peak_mb"])
        self.assertIsInstance(d["sweep"]["swapouts_delta"], int)

        for x in rows:
            if x["warmup"]:
                continue
            for q in x["requests_detail"]:
                self.assertTrue(q["ok"])
                # Four streamed deltas leave three inter-delta gaps.
                self.assertEqual(len(q["itl_s"]), 3)

        # Every level sent the same user prompt and completion budget.
        self.assertEqual({b["max_tokens"] for b in self.fake.bodies}, {4})
        self.assertEqual(len({b["messages"][-1]["content"] for b in self.fake.bodies}), 1)
        # 1+2 warmup requests, then two measured rounds of 1+2 requests.
        self.assertEqual(len(self.fake.bodies), 3 + 2 * 3)

        with open(os.path.join(self.tmp, "fake.md")) as f:
            md = f.read()
        self.assertIn("| 1 |", md)
        self.assertIn("| 2 |", md)
        self.assertIn("TTFT p99 ms", md)
        self.assertIn("not a baseline", md)

    def test_existing_arm_mode_is_unchanged(self):
        self.start_fake()
        r = self.run_bench("--arms", "decode", "--reps", "1")
        self.assertEqual(r.returncode, 0, r.stderr)
        d = self.load("fake.json")
        self.assertEqual(len(d["arms"]["decode"]["rows"]), 2)
        self.assertNotIn("sweep", d)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "fake.md")))

    def test_failed_rounds_are_reported_not_averaged(self):
        self.start_fake(fail=True)
        r = self.run_bench("--arms", "sweep", "--concurrency", "1",
                           "--sweep-reps", "1", "--sweep-tokens", "4")
        self.assertEqual(r.returncode, 0, r.stderr)
        s = self.load("fake.json")["sweep"]["summary"][0]
        self.assertEqual(s["rounds"], 0)
        self.assertEqual(s["invalid_rounds"], 1)
        self.assertIsNone(s["aggregate_tok_s_median"])
        with open(os.path.join(self.tmp, "fake.md")) as f:
            md = f.read()
        self.assertIn("| 1 | - |", md)

    def test_missing_usage_falls_back_to_streamed_chunks(self):
        self.start_fake(usage=False)
        r = self.run_bench("--arms", "sweep", "--concurrency", "1",
                           "--sweep-reps", "1", "--sweep-tokens", "4")
        self.assertEqual(r.returncode, 0, r.stderr)
        s = self.load("fake.json")["sweep"]["summary"][0]
        self.assertGreater(s["aggregate_tok_s_median"], 0)
        self.assertEqual(s["completion_tokens"], 4)


class PercentileTest(unittest.TestCase):
    def test_hand_derived_quantiles(self):
        self.assertEqual(hb.percentile([1, 2, 3, 4], 0.50), 2.5)
        self.assertEqual(hb.percentile([10], 0.99), 10)
        self.assertIsNone(hb.percentile([], 0.50))
        self.assertAlmostEqual(hb.percentile([1, 2, 3, 4], 0.99), 3.97)
        self.assertEqual(hb.percentile([None, 2, None], 0.50), 2)


class WatchdogTest(unittest.TestCase):
    def test_sweep_aborts_when_the_swap_watchdog_trips(self):
        class Watch:
            tripped = "swapout 9999 pages/s"

        class Client:
            watch = Watch()

            def chat(self, *args, **kwargs):
                return {"ok": True, "completion_tokens": 1, "ttft_s": 0.01, "itl_s": []}

        self.assertRaises(hb.Abort, hb.arm_sweep, Client(), [1], 1, 4)


if __name__ == "__main__":
    unittest.main()
