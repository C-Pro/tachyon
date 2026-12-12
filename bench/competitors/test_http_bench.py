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


# The guard is stubbed for the whole module: these tests drive stub servers,
# so the real preflight would only measure whatever else runs on the host (a
# held model lock or a swapping machine turns every run into a refusal or an
# invalid result). The stub answers like a quiet host.
QUIET_GUARD = """#!/bin/sh
case "$1" in
  check) echo '{"ok":true,"forced":false,"plan_mb":0,"free_mb":100000,"busy":null,"refusals":[],"swapouts":0,"page_size":16384,"gpu_util":null}' ;;
  sample) echo '{"swapouts":0,"page_size":16384,"gpu_util":null,"free_mb":100000}' ;;
  *) "$@" ;;
esac
"""
_guard_dir = None


def setUpModule():
    global _guard_dir
    _guard_dir = tempfile.mkdtemp()
    path = os.path.join(_guard_dir, "bench-guard.sh")
    with open(path, "w") as f:
        f.write(QUIET_GUARD)
    os.chmod(path, 0o755)
    os.environ["TACHYON_BENCH_GUARD"] = path


def tearDownModule():
    os.environ.pop("TACHYON_BENCH_GUARD", None)
    shutil.rmtree(_guard_dir, ignore_errors=True)


class FakeServer:
    """Streams `tokens` text deltas per request and records the request bodies."""

    def __init__(self, tokens=4, usage=True, fail=False, done=True, finish="stop", tokens_per_chunk=1):
        self.tokens = tokens
        self.done = done
        self.tokens_per_chunk = tokens_per_chunk
        self.finish = finish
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
                final = {"choices": [{"index": 0, "delta": {}, "finish_reason": outer.finish}]}
                if outer.usage:
                    final["usage"] = {"prompt_tokens": 7, "completion_tokens": outer.tokens * outer.tokens_per_chunk}
                if outer.finish is not None or outer.usage:
                    self.wfile.write(("data: " + json.dumps(final) + "\n\n").encode())
                if outer.done:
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
        self.assertIn("| 1 | 0/1 INVALID | - |", md)
        self.assertIn("1 of 1 rounds left out", md)

    def sweep_summary_of(self, **kwargs):
        self.start_fake(**kwargs)
        r = self.run_bench("--arms", "sweep", "--concurrency", "1",
                           "--sweep-reps", "1", "--sweep-tokens", "4")
        self.assertEqual(r.returncode, 0, r.stderr)
        return self.load("fake.json")["sweep"]["summary"][0]

    def test_stream_without_a_terminal_event_is_not_a_valid_round(self):
        # EOF with no [DONE] and no finish_reason: a dropped connection.
        s = self.sweep_summary_of(done=False, finish=None, usage=False)
        self.assertEqual((s["rounds"], s["invalid_rounds"]), (0, 1))
        self.assertEqual(s["invalid_request_rounds"], 1)

    def test_finished_stream_without_tokens_is_not_a_valid_round(self):
        s = self.sweep_summary_of(tokens=0)
        self.assertEqual((s["rounds"], s["invalid_rounds"]), (0, 1))

    def test_done_alone_is_a_terminal_event(self):
        s = self.sweep_summary_of(finish=None)
        self.assertEqual((s["rounds"], s["invalid_rounds"]), (1, 0))

    def test_table_shows_sample_counts_and_chunk_ratio(self):
        s = self.sweep_summary_of()
        self.assertEqual(s["ttft_n"], 1)
        self.assertEqual(s["itl_n"], 3)
        self.assertEqual(s["chunks_per_token"], 1.0)
        with open(os.path.join(self.tmp, "fake.md")) as f:
            md = f.read()
        self.assertIn("| 1 | 1/1 |", md)
        self.assertIn("TTFT p99 ms (n)", md)
        self.assertIn("(1) |", md)

    def test_short_requests_are_flagged(self):
        # The fake streams 4 tokens; the sweep asks for 16.
        self.start_fake(tokens=4)
        r = self.run_bench("--arms", "sweep", "--concurrency", "1",
                           "--sweep-reps", "1", "--sweep-tokens", "16")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.load("fake.json")["sweep"]["summary"][0]["short_requests"], 1)
        with open(os.path.join(self.tmp, "fake.md")) as f:
            self.assertIn("stopped before 16 tokens", f.read())

    def test_multi_token_chunks_are_flagged(self):
        # Each chunk carries two tokens: ITL is per chunk, not per token.
        s = self.sweep_summary_of(tokens=4, tokens_per_chunk=2)
        self.assertEqual(s["chunks_per_token"], 0.5)
        with open(os.path.join(self.tmp, "fake.md")) as f:
            self.assertIn("ITL is per chunk and not per token", f.read())


class SwapInvalidTest(unittest.TestCase):
    PAGE = 16384

    def test_limit_is_256_mib(self):
        limit_pages = 256 * 1024 * 1024 // self.PAGE
        self.assertFalse(hb.swap_invalid(limit_pages, self.PAGE))
        self.assertTrue(hb.swap_invalid(limit_pages + 1, self.PAGE))
        self.assertFalse(hb.swap_invalid(0, self.PAGE))

    def test_moderate_swap_below_the_watchdog_rate_invalidates_the_round(self):
        # Warmup round reads 0 -> 0; the measured round reads 0 -> 90000 pages,
        # about 1.4 GiB at 16 KiB, spread thin enough to stay under the
        # 2000 pages/s watchdog.
        reads = iter([0, 0, 0, 90_000])
        orig_swapouts, orig_invalid = hb.swapouts, hb.swap_invalid
        hb.swapouts = lambda: next(reads)
        hb.swap_invalid = lambda pages, page_bytes=None: orig_invalid(pages, self.PAGE)
        self.addCleanup(setattr, hb, "swapouts", orig_swapouts)
        self.addCleanup(setattr, hb, "swap_invalid", orig_invalid)

        class Watch:
            tripped = None

        class Client:
            watch = Watch()

            def chat(self, *args, **kwargs):
                return {"ok": True, "completion_tokens": 4, "chunks": 4, "ttft_s": 0.01,
                        "itl_s": [0.01] * 3}

        rows = hb.arm_sweep(Client(), [1], 1, 4)
        self.assertEqual([r["swap_invalid"] for r in rows], [False, True])
        summary = hb.sweep_summary(rows)[0]
        self.assertEqual((summary["rounds"], summary["invalid_rounds"]), (0, 1))
        self.assertEqual(summary["invalid_swap_rounds"], 1)
        self.assertIsNone(summary["aggregate_tok_s_median"])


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
