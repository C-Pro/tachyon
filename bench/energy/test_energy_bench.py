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


class StubWatch:
    """Stands in for host.HostWatch: no top, ioreg, lsof or guard script runs."""

    start_reasons: list = []
    end_reasons: list = []
    instances: list = []

    def __init__(self, base_url, max_foreign_cpu=50.0):
        self.base_url = base_url
        self.max_foreign_cpu = max_foreign_cpu
        self.started = self.stopped = False
        StubWatch.instances.append(self)

    def preflight(self):
        return list(StubWatch.start_reasons)

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True
        return list(StubWatch.end_reasons)

    def report(self, reasons):
        return {"busy": bool(reasons), "reasons": reasons}


class MainTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="energy-test-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        StubSampler.pressure = "nominal"
        StubSampler.instances = []
        StubWatch.start_reasons = []
        StubWatch.end_reasons = []
        StubWatch.instances = []
        self.prefill_ttft = 3.0
        self.prefill_prompt_tokens = 4096
        self.calls = 0
        self.fail_at = None  # raise KeyboardInterrupt on this client call
        self.swapouts = iter([0, 0])
        self.window_s = 6.0
        self.finish = "length"

        saved = {
            "PowerSampler": eb.PowerSampler,
            "HostWatch": eb.host.HostWatch,
            "stream": eb.Client.stream,
            "_swapouts": eb._swapouts,
            "_speed_limit": eb._speed_limit,
            "_swap_used_bytes": eb._swap_used_bytes,
            "argv": sys.argv,
            "sigterm": signal.getsignal(signal.SIGTERM),
        }

        def restore():
            eb.PowerSampler = saved["PowerSampler"]
            eb.host.HostWatch = saved["HostWatch"]
            eb.Client.stream = saved["stream"]
            eb._swapouts = saved["_swapouts"]
            eb._speed_limit = saved["_speed_limit"]
            eb._swap_used_bytes = saved["_swap_used_bytes"]
            sys.argv = saved["argv"]
            signal.signal(signal.SIGTERM, saved["sigterm"])

        self.addCleanup(restore)
        eb.PowerSampler = StubSampler
        eb.host.HostWatch = StubWatch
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
        if max_tokens == 1:  # a prefill request: one token after the whole prompt
            sampler.last = max(sampler.last, now + self.prefill_ttft)
            return {"ok": True, "t_start": now, "ttft_s": self.prefill_ttft,
                    "decode_window_s": 0.0, "tokens": 1, "chunks": 1,
                    "prompt_tokens": self.prefill_prompt_tokens, "finish": "length"}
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

    def test_prefill_energy_is_integrated_over_the_prefill_windows(self):
        code, report = self.run_main("--reps", "2")
        self.assertEqual(code, 0)
        prefill = report["summary"]["prefill"]
        # 3 s windows at 20 W: four requests reach the 10 s minimum.
        self.assertEqual(prefill["requests"], 4)
        self.assertTrue(prefill["valid"])
        self.assertAlmostEqual(prefill["window_s"], 12.0, places=3)
        self.assertEqual(prefill["prompt_tokens"], 4 * 4096)
        self.assertAlmostEqual(prefill["j_per_prompt_token"], 20.0 * 12.0 / (4 * 4096), places=5)
        self.assertEqual(len(report["prefill_reps"]), 4)
        self.assertEqual(report["workload"]["prefill_tokens"], 4096)

    def test_prefill_without_prompt_token_counts_is_invalid(self):
        self.prefill_prompt_tokens = None
        code, report = self.run_main("--reps", "2")
        self.assertEqual(code, 3)
        self.assertIsNone(report["summary"]["prefill"]["j_per_prompt_token"])
        self.assertIn("no prefill energy window", " ".join(report["validation"]["invalid_reasons"]))

    def test_too_short_prefill_windows_are_invalid(self):
        self.prefill_ttft = 0.2
        code, report = self.run_main("--reps", "2")
        self.assertEqual(code, 3)
        self.assertIsNone(report["summary"]["prefill"]["j_per_prompt_token"])
        self.assertEqual(report["summary"]["prefill"]["requests"], eb.PREFILL_MAX_REPS)

    def test_prefill_can_be_skipped(self):
        code, report = self.run_main("--reps", "2", "--prefill-tokens", "0")
        self.assertEqual(code, 0)
        self.assertIsNone(report["summary"]["prefill"])
        self.assertEqual(report["prefill_reps"], [])

    def test_busy_host_at_the_start_refuses_the_run(self):
        StubWatch.start_reasons = ["guard: another model process is running"]
        sys.argv = ["energy_bench.py", "--out", self.tmp, "--label", "t", "--cooldown", "0"]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = eb.main()
        self.assertEqual(code, 3)
        self.assertEqual(self.calls, 0)  # no request reached the server
        self.assertEqual(StubSampler.instances, [])  # powermetrics never started
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "t-energy.json")))

    def test_allow_busy_runs_and_records_the_run_as_invalid(self):
        StubWatch.start_reasons = ["other processes use 120% of a core"]
        code, report = self.run_main("--reps", "2", "--allow-busy")
        self.assertEqual(code, 3)
        self.assertFalse(report["validation"]["valid"])
        self.assertFalse(report["validation"]["quiet_host"])
        self.assertIn("busy host: other processes use 120% of a core",
                      report["validation"]["invalid_reasons"])
        self.assertTrue(StubWatch.instances[0].stopped)

    def test_load_that_starts_during_the_run_invalidates_it(self):
        StubWatch.end_reasons = ["guard (during or after the run): model lock held by another process"]
        code, report = self.run_main("--reps", "2")
        self.assertEqual(code, 3)
        self.assertFalse(report["validation"]["quiet_host"])
        self.assertTrue(any(r.startswith("busy host: guard") for r in report["validation"]["invalid_reasons"]))
        self.assertTrue(StubWatch.instances[0].started)

    def test_clean_run_records_the_host_block(self):
        _, report = self.run_main("--reps", "2")
        self.assertTrue(report["validation"]["quiet_host"])
        self.assertFalse(report["validation"]["host"]["busy"])

    def test_no_host_check_is_recorded_as_invalid(self):
        code, report = self.run_main("--reps", "2", "--no-host-check")
        self.assertEqual(code, 3)
        self.assertEqual(StubWatch.instances, [])
        self.assertIsNone(report["validation"]["host"])
        self.assertIn("busy-host checks skipped", " ".join(report["validation"]["invalid_reasons"]))

    def test_interrupted_run_still_stops_the_watch(self):
        self.fail_at = 4
        self.run_main("--reps", "5")
        self.assertTrue(StubWatch.instances[0].stopped)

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
        # One page past 256 MiB at this host's page size (16 KiB on Apple
        # silicon, 4 KiB on most Linux runners).
        self.swapouts = iter([0, eb.SWAP_LIMIT_BYTES // os.sysconf("SC_PAGE_SIZE") + 1])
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


class PrefillTest(unittest.TestCase):
    def test_prompts_are_deterministic_and_differ_by_their_first_words(self):
        one = eb.build_prefill_prompt(100, 1)
        self.assertEqual(one, eb.build_prefill_prompt(100, 1))
        self.assertNotEqual(one, eb.build_prefill_prompt(100, 2))
        self.assertEqual(one.split("\n", 1)[1], eb.build_prefill_prompt(100, 2).split("\n", 1)[1])
        self.assertEqual(len(eb.build_prefill_prompt(100, 1).split("\n", 1)[1].split()), 100)

    def test_the_first_request_sizes_the_prompt_from_the_servers_token_count(self):
        sizes = []

        class Client:
            def stream(self, prompt, max_tokens):
                sizes.append(len(prompt.split("\n", 1)[1].split()))
                # The server counts 2 tokens per word.
                return {"ok": True, "t_start": 0.0, "ttft_s": 6.0, "prompt_tokens": sizes[-1] * 2}

        reqs = eb.run_prefill(Client(), 4000, 10.0)
        self.assertEqual(len(reqs), 2)
        self.assertAlmostEqual(sizes[1], 2000, delta=2)  # 4000 tokens at 2 per word
        self.assertEqual(reqs[1]["phase"], "prefill")

    def test_a_failed_request_ends_the_phase(self):
        class Client:
            def stream(self, prompt, max_tokens):
                return {"ok": False, "t_start": 0.0, "error": "HTTP 500"}

        reqs = eb.run_prefill(Client(), 4000, 10.0)
        self.assertEqual(len(reqs), 1)
        eb.attach_prefill_energy(reqs[0], [])
        self.assertEqual(reqs[0]["prefill_reason"], "request failed")

    def test_partial_power_coverage_gives_no_prefill_energy(self):
        req = {"ok": True, "t_start": 100.0, "ttft_s": 4.0, "prompt_tokens": 4096}
        samples = [{"t_s": 101.0 + i * 0.2, "elapsed_s": 0.2, "combined_w": 20.0} for i in range(5)]
        eb.attach_prefill_energy(req, samples)
        self.assertIsNone(req["prefill_energy_j"])
        self.assertIn("cover", req["prefill_reason"])


if __name__ == "__main__":
    unittest.main()
