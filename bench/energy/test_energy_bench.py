"""End-to-end tests of energy_bench.main() with a stub sampler and stub client.

No sudo, no powermetrics, no server and no model: the sampler returns a
synthetic power trace and the client returns canned requests, so the tests cover
what `--self-test` cannot: the exit paths and the report main() writes.

    python3 -m unittest discover -s bench/energy -p 'test_*.py'
"""

import contextlib
import io
import json
import os
import shutil
import signal
import sys
import tempfile
import time
import unittest

import energy_bench as eb


class StubSampler:
    """Stands in for PowerSampler: a flat 20 W trace covering the whole run."""

    pressure = "nominal"
    instances: list = []

    def __init__(self, interval_ms=200):
        self.argv = ["stub"]
        self.t0 = 0.0
        self.error = None
        self.raw = []
        self.stops = 0
        self.last = 0.0
        StubSampler.instances.append(self)

    def start(self):
        self.t0 = time.monotonic()

    def stop(self):
        self.stops += 1
        n = int((self.last + 2.0 - self.t0) / 0.2)
        return [
            {
                "t_s": self.t0 + (i + 1) * 0.2,
                "elapsed_s": 0.2,
                "combined_w": 20.0,
                "pressure": StubSampler.pressure,
            }
            for i in range(n)
        ]


class MainTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="energy-test-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        StubSampler.pressure = "nominal"
        StubSampler.instances = []
        self.calls = 0
        self.fail_at = None  # raise KeyboardInterrupt on this client call
        self.swapouts = iter([0, 0])
        self.window_s = 6.0
        self.finish = "length"

        saved = {
            "PowerSampler": eb.PowerSampler,
            "stream": eb.Client.stream,
            "_swapouts": eb._swapouts,
            "_speed_limit": eb._speed_limit,
            "_swap_used_bytes": eb._swap_used_bytes,
            "argv": sys.argv,
            "sigterm": signal.getsignal(signal.SIGTERM),
        }

        def restore():
            eb.PowerSampler = saved["PowerSampler"]
            eb.Client.stream = saved["stream"]
            eb._swapouts = saved["_swapouts"]
            eb._speed_limit = saved["_speed_limit"]
            eb._swap_used_bytes = saved["_swap_used_bytes"]
            sys.argv = saved["argv"]
            signal.signal(signal.SIGTERM, saved["sigterm"])

        self.addCleanup(restore)
        eb.PowerSampler = StubSampler
        eb.Client.stream = lambda client, prompt, max_tokens: self.stream(prompt, max_tokens)
        eb._swapouts = lambda: next(self.swapouts)
        eb._speed_limit = lambda: 100
        eb._swap_used_bytes = lambda: 0

    def stream(self, prompt, max_tokens):
        self.calls += 1
        if self.fail_at == self.calls:
            raise KeyboardInterrupt
        now = time.monotonic()
        sampler = StubSampler.instances[-1]
        if max_tokens == 8:
            return {"ok": True, "t_start": now, "ttft_s": 0.0, "decode_window_s": 0.1,
                    "tokens": 8, "chunks": 8, "finish": "length", "decode_tok_s": 70.0}
        sampler.last = now + 0.1 + self.window_s
        return {"ok": True, "t_start": now, "ttft_s": 0.1, "decode_window_s": self.window_s,
                "tokens": 300, "usage_tokens": 300, "chunks": 300, "decode_tok_s": 50.0,
                "finish": self.finish, "itl_ms_p50": 20.0, "itl_ms_p99": 25.0}

    def run_main(self, *args):
        sys.argv = ["energy_bench.py", "--out", self.tmp, "--label", "t", "--cooldown", "0",
                    "--api-key", "sk-test-secret", *args]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = eb.main()
        with open(os.path.join(self.tmp, "t-energy.json")) as f:
            return code, json.load(f)

    def test_clean_run_is_valid(self):
        code, report = self.run_main("--reps", "2")
        self.assertEqual(code, 0)
        self.assertTrue(report["validation"]["valid"])
        self.assertTrue(report["validation"]["complete"])
        self.assertEqual(report["summary"]["valid_reps"], 2)
        # 20 W over the window, 300 tokens: 6 s * 20 W / 300.
        self.assertAlmostEqual(report["summary"]["j_per_token"], 0.4, places=2)
        self.assertEqual(StubSampler.instances[0].stops, 1)

    def test_api_key_is_not_written_to_the_report(self):
        _, report = self.run_main("--reps", "1")
        self.assertNotIn("sk-test-secret", json.dumps(report))
        self.assertIn("REDACTED", report["command"]["argv"])

    def test_interrupt_stops_the_sampler_and_keeps_collected_reps(self):
        self.fail_at = 4  # warmup, two measured reps, then Ctrl-C on the third
        code, report = self.run_main("--reps", "5")
        self.assertEqual(code, 130)
        self.assertEqual(len(report["reps"]), 2)
        self.assertFalse(report["validation"]["complete"])
        self.assertFalse(report["validation"]["valid"])
        self.assertIn("interrupted", " ".join(report["validation"]["invalid_reasons"]))
        self.assertEqual(StubSampler.instances[0].stops, 1)
        # The two finished reps keep their energy.
        self.assertEqual(report["summary"]["valid_reps"], 2)

    def test_throttled_pressure_marks_the_run_invalid(self):
        StubSampler.pressure = "moderate"
        code, report = self.run_main("--reps", "2")
        self.assertEqual(code, 3)
        self.assertFalse(report["validation"]["valid"])
        self.assertIn("thermal pressure reached moderate", report["validation"]["invalid_reasons"])
        self.assertFalse(report["summary"]["valid"])

    def test_swap_outs_past_the_limit_mark_the_run_invalid(self):
        self.swapouts = iter([0, 20000])  # pages; 20000 * page size > 256 MiB
        code, report = self.run_main("--reps", "2")
        self.assertEqual(code, 3)
        self.assertFalse(report["validation"]["quiet_host"])
        self.assertTrue(any("swapped out" in r for r in report["validation"]["invalid_reasons"]))

    def test_short_answer_fails_loudly_with_the_reason(self):
        self.window_s = 2.0
        self.finish = "stop"
        code, report = self.run_main("--reps", "2")
        self.assertEqual(code, 3)
        self.assertEqual(report["summary"]["valid_reps"], 0)
        self.assertIsNone(report["summary"]["j_per_token"])
        reasons = " ".join(report["validation"]["invalid_reasons"])
        self.assertIn("no repetition produced an energy window", reasons)
        self.assertIn("stopped by itself", reasons)

    def test_sustained_run_reports_settle_time(self):
        # One request is too little to say when throughput settled.
        code, report = self.run_main("--mode", "sustained", "--duration", "0.01",
                                     "--warmup-s", "0", "--bucket-s", "10")
        self.assertEqual(code, 0)
        self.assertIn("settle_s", report["summary"])
        self.assertIsNone(report["summary"]["settle_s"])
        self.assertTrue(report["summary"]["valid"])

    def test_sustained_run_under_thermal_pressure_is_invalid(self):
        StubSampler.pressure = "heavy"
        code, report = self.run_main("--mode", "sustained", "--duration", "0.01",
                                     "--warmup-s", "0", "--bucket-s", "10")
        self.assertEqual(code, 3)
        self.assertIn("thermal pressure reached heavy", report["validation"]["invalid_reasons"])


if __name__ == "__main__":
    unittest.main()
