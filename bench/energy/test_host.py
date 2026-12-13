"""Tests of the busy-host checks with stub commands.

Nothing here runs top, ioreg, lsof, ps or tools/bench-guard.sh: every command
goes through a stub runner, and the guard script is a temporary file, so no
model lock is read or taken.

    python3 -m unittest discover -s bench/energy -p 'test_*.py'
"""

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import host

TOP_TWO_SAMPLES = """\
Processes: 400 total
PID    COMMAND          %CPU
1      launchd          90.0
200    stale            80.0

Processes: 400 total
PID    COMMAND          %CPU
300    qwen4_speed      35.5
391    mds              41.1
0      kernel_task      18.1
777    my command       12.0
"""

def completed(stdout="", returncode=0, stderr=""):
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


class StubRun:
    """Routes a command by its first word; records the calls."""

    def __init__(self, **routes):
        self.routes = routes
        self.calls = []

    def __call__(self, argv, **kwargs):
        self.calls.append(list(argv))
        route = self.routes.get(Path(argv[0]).name, completed())
        return route(argv) if callable(route) else route


class ParseTest(unittest.TestCase):
    def test_top_uses_the_last_sample_only(self):
        rows = host.parse_top(TOP_TWO_SAMPLES)
        self.assertEqual([r["pid"] for r in rows], [300, 391, 0, 777])
        self.assertEqual(rows[3]["command"], "my command")
        self.assertEqual(rows[1]["cpu_pct"], 41.1)

    def test_tree_of_follows_children_and_grandchildren(self):
        table = host.parse_ps_table("10 1\n11 10\n12 11\n20 1\nbad line\n")
        self.assertEqual(host.tree_of([10], table), {10, 11, 12})
        self.assertEqual(host.tree_of([99], table), {99})

    def test_foreign_cpu_excludes_the_bench_the_server_and_kernel_task(self):
        run = StubRun(top=completed(TOP_TWO_SAMPLES))
        sample = host.foreign_cpu({300}, run)
        # 391 (41.1) and 777 (12.0) remain; 300 is the server, 0 is kernel_task.
        self.assertAlmostEqual(sample["total_pct"], 53.1)
        self.assertEqual(sample["top"][0]["command"], "mds")

    def test_foreign_cpu_is_none_when_top_fails(self):
        self.assertIsNone(host.foreign_cpu(set(), StubRun(top=completed("", 1))))

    def test_gpu_util(self):
        out = '| |   "PerformanceStatistics" = {"Device Utilization %"=96,"Renderer Utilization %"=3}'
        self.assertEqual(host.gpu_util(StubRun(ioreg=completed(out))), 96.0)
        self.assertIsNone(host.gpu_util(StubRun(ioreg=completed("nothing"))))

    def test_server_port(self):
        self.assertEqual(host.server_port("http://127.0.0.1:9000/v1"), 9000)
        self.assertIsNone(host.server_port("http://localhost/v1"))


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="host-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def script(self, text):
        path = self.tmp / "guard.sh"
        path.write_text(text)
        return path

    def test_a_guard_without_check_mode_is_reported_unavailable(self):
        record = host.guard_check("http://127.0.0.1:9000/v1", self.script("#!/bin/sh\nexit 0\n"),
                                  StubRun())
        self.assertEqual(record["mode"], "unavailable")
        self.assertTrue(record["ok"])

    def test_a_missing_guard_is_unavailable(self):
        record = host.guard_check("http://127.0.0.1:9000/v1", self.tmp / "none.sh", StubRun())
        self.assertEqual(record["mode"], "unavailable")

    def test_check_gets_the_server_port_allowed_and_refusals_are_reported(self):
        script = self.script('case "$1" in check|sample|run) ;; esac\n')
        reply = json.dumps({"ok": False, "refusals": ["model lock held by pid 5"]})
        run = StubRun(**{"guard.sh": completed(reply, 1)})
        record = host.guard_check("http://127.0.0.1:9000/v1", script, run)
        self.assertEqual(run.calls[0][1:], ["check", "--json", "--allow-port", "9000"])
        self.assertFalse(record["ok"])
        self.assertEqual(record["refusals"], ["model lock held by pid 5"])

    def test_a_passing_check(self):
        script = self.script('case "$1" in check|sample|run) ;; esac\n')
        run = StubRun(**{"guard.sh": completed(json.dumps({"ok": True, "refusals": []}), 0)})
        self.assertTrue(host.guard_check("http://127.0.0.1:9000/v1", script, run)["ok"])

    def test_a_failing_check_without_json_still_refuses(self):
        script = self.script('case "$1" in check|sample|run) ;; esac\n')
        run = StubRun(**{"guard.sh": completed("", 2, "boom")})
        record = host.guard_check("http://127.0.0.1:9000/v1", script, run)
        self.assertFalse(record["ok"])
        self.assertEqual(record["refusals"], ["boom"])


class WatchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="host-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.guard = self.tmp / "guard.sh"
        self.guard.write_text('case "$1" in check|sample|run) ;; esac\n')
        self.slept = []
        real_sleep = host.time.sleep
        host.time.sleep = lambda s: self.slept.append(s)
        self.addCleanup(setattr, host.time, "sleep", real_sleep)

    def watch(self, **routes):
        routes.setdefault("guard.sh", completed(json.dumps({"ok": True, "refusals": []}), 0))
        routes.setdefault("ps", completed("1 0\n300 1\n"))
        routes.setdefault("lsof", completed("300\n"))
        routes.setdefault("ioreg", completed('"Device Utilization %"=0'))
        routes.setdefault("top", completed("PID COMMAND %CPU\n300 server 70.0\n5 safari 3.0\n"))
        return host.HostWatch("http://127.0.0.1:9000/v1", guard_script=self.guard,
                              run=StubRun(**routes), period_s=0.01)

    def test_a_quiet_host_has_no_reasons(self):
        watch = self.watch()
        self.assertEqual(watch.preflight(), [])
        self.assertEqual(watch.stop(), [])
        report = watch.report([])
        self.assertFalse(report["busy"])
        self.assertEqual(report["gpu_idle_start_pct"], 0.0)
        self.assertEqual(report["foreign_cpu_max_pct"], 3.0)  # the server's 70% is not counted

    def test_other_processes_over_the_limit(self):
        top = completed("PID COMMAND %CPU\n300 server 70.0\n8 xcodebuild 180.0\n")
        reasons = self.watch(top=top).preflight()
        self.assertEqual(len(reasons), 1)
        self.assertIn("xcodebuild 180%", reasons[0])

    def test_gpu_in_use_while_the_server_is_idle(self):
        reasons = self.watch(ioreg=completed('"Device Utilization %"=88')).preflight()
        self.assertTrue(any("GPU utilization 88%" in r for r in reasons))

    def test_guard_refusal_at_the_start(self):
        guard = completed(json.dumps({"ok": False, "refusals": ["another model process: qwen4_dflash"]}), 1)
        reasons = self.watch(**{"guard.sh": guard}).preflight()
        self.assertEqual(reasons, ["guard: another model process: qwen4_dflash"])

    def test_load_that_appears_during_the_run_is_found_at_stop(self):
        watch = self.watch()
        self.assertEqual(watch.preflight(), [])
        watch.run.routes["top"] = completed("PID COMMAND %CPU\n9 ffmpeg 250.0\n")
        watch.run.routes["guard.sh"] = completed(json.dumps({"ok": False, "refusals": ["lock held"]}), 1)
        reasons = watch.stop()
        self.assertTrue(any("ffmpeg 250%" in r for r in reasons))
        self.assertTrue(any(r == "guard (during or after the run): lock held" for r in reasons))

    def test_the_limit_is_adjustable(self):
        top = completed("PID COMMAND %CPU\n8 build 80.0\n")
        watch = self.watch(top=top)
        watch.max_foreign_cpu = 100.0
        self.assertEqual(watch.preflight(), [])


if __name__ == "__main__":
    unittest.main()
