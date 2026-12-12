"""Self-tests for tools/bench-guard.sh, the shared bench preflight.

Run: python3 -m unittest discover -s harness/soak/tests -p 'test_*.py' -v
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GUARD = ROOT / "tools" / "bench-guard.sh"
HTTP_BENCH = ROOT / "bench" / "competitors" / "http_bench.py"

# A python process whose script is named like a model server, so the guard's
# python-server detection can be tested without any real model: the module
# name is replaced through GUARD_PY_MODULE.
FAKE_SERVER = (
    "import socket, sys, time\n"
    "s = socket.socket(); s.bind(('127.0.0.1', 0)); s.listen(1)\n"
    "print(s.getsockname()[1], flush=True)\n"
    "time.sleep(float(sys.argv[1]))\n"
)


def _isolated_env(tmp: str) -> dict[str, str]:
    """A lock of its own and no process-name matches, so a test does not depend
    on what else runs on the host (another bench may hold the real lock)."""
    env = os.environ.copy()
    env.update({
        "GUARD_LOCK_DIR": str(Path(tmp) / "lock"),
        "GUARD_PROC_NAMES": "",
        "GUARD_PY_MODULE": "guardtest_model",
    })
    return env


def _guard(*args: str, env=None) -> subprocess.CompletedProcess[str]:
    # Never the real lock or the host's model processes: another bench may be
    # running there.
    with tempfile.TemporaryDirectory() as tmp:
        return subprocess.run(["bash", str(GUARD), *args], capture_output=True,
                              text=True, cwd=str(ROOT),
                              env=env if env is not None else _isolated_env(tmp))


def fake_server(tmp: str, seconds: float = 60.0):
    """Start the fake model server; returns (process, port)."""
    script = Path(tmp) / "guardtest_model.server"
    script.write_text(FAKE_SERVER)
    proc = subprocess.Popen([sys.executable, str(script), str(seconds)],
                            stdout=subprocess.PIPE, text=True)
    return proc, int(proc.stdout.readline())


def wait_for(path: Path, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not path.exists():
        if time.monotonic() > deadline:
            raise AssertionError(f"{path} did not appear")
        time.sleep(0.05)


def _record(proc: subprocess.CompletedProcess[str]) -> dict:
    return json.loads(proc.stdout.strip().splitlines()[-1])


class GuardPreflight(unittest.TestCase):
    def test_refuses_below_plan(self):
        proc = _guard("check", "--json", "--plan-mb", "1000000000")
        self.assertEqual(proc.returncode, 3, proc.stderr)
        record = _record(proc)
        self.assertFalse(record["ok"])
        self.assertFalse(record["forced"])
        self.assertTrue(any("plan" in reason for reason in record["refusals"]),
                        record["refusals"])

    def test_force_records_override(self):
        proc = _guard("check", "--json", "--plan-mb", "1000000000", "--force")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        record = _record(proc)
        self.assertTrue(record["ok"])
        self.assertTrue(record["forced"])
        self.assertTrue(record["refusals"])
        self.assertIsNotNone(record["free_mb"])

    def test_unreadable_free_memory_refuses_with_a_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {**_isolated_env(tmp), "GUARD_FREE_MB": "none"}
            refused = _guard("check", "--json", "--plan-mb", "1000", env=env)
            forced = _guard("check", "--json", "--plan-mb", "1000", "--force", env=env)
            no_plan = _guard("check", "--json", env=env)
            ran = _guard("--plan-mb", "1000", "--", "true", env=env)
            ran_forced = _guard("--plan-mb", "1000", "--force", "--", "true", env=env)
        self.assertEqual(refused.returncode, 3, refused.stderr)
        record = _record(refused)
        self.assertFalse(record["ok"])
        self.assertIsNone(record["free_mb"])
        self.assertTrue(any("unreadable" in reason for reason in record["refusals"]),
                        record["refusals"])
        self.assertEqual(forced.returncode, 0, forced.stderr)
        self.assertTrue(_record(forced)["forced"])
        # No plan, nothing to compare: not a refusal.
        self.assertEqual(no_plan.returncode, 0, no_plan.stderr)
        self.assertEqual(ran.returncode, 3, ran.stderr)
        self.assertEqual(ran_forced.returncode, 0, ran_forced.stderr)
        self.assertIn("unreadable", ran_forced.stdout)

    def test_free_memory_hook_is_a_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {**_isolated_env(tmp), "GUARD_FREE_MB": "500"}
            short = _guard("check", "--json", "--plan-mb", "1000", env=env)
            enough = _guard("check", "--json", "--plan-mb", "400", env=env)
        self.assertEqual(short.returncode, 3)
        self.assertEqual(_record(short)["free_mb"], 500)
        self.assertEqual(enough.returncode, 0, enough.stderr)

    def test_sample_shape(self):
        proc = _guard("sample", "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        sample = _record(proc)
        for key in ("swapouts", "page_size", "gpu_util", "free_mb"):
            self.assertIn(key, sample)
        self.assertIsInstance(sample["swapouts"], int)
        self.assertGreater(sample["page_size"], 0)


class GuardLock(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name
        self.env = _isolated_env(self.tmp)
        self.lock = Path(self.tmp) / "lock"
        self.children: list[subprocess.Popen] = []

    def tearDown(self):
        for child in self.children:
            try:  # the whole group: the wrapper's `sleep` child too
                os.killpg(child.pid, 9)
            except (ProcessLookupError, PermissionError):
                child.kill()
            child.wait()
            if child.stdout:
                child.stdout.close()
        self._tmp.cleanup()

    def _spawn(self, *argv) -> subprocess.Popen:
        proc = subprocess.Popen(list(argv), stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
        self.children.append(proc)
        return proc

    def _foreign_lock(self) -> subprocess.Popen:
        """A lock held by a live process that is not our ancestor."""
        owner = self._spawn("sleep", "60")
        self.lock.mkdir()
        (self.lock / "owner").write_text(f"{owner.pid} other 00:00:00\n")
        return owner

    def test_bench_under_run_passes_its_own_check(self):
        # run takes the lock under its own pid and starts the bench as a child;
        # the bench's check (what every Rust probe and Python harness calls)
        # must see that wrapper as the owner, not as another model process.
        bench = Path(self.tmp) / "fake_bench.sh"
        # Not `exec`: the check must be a grandchild of run, as in a Rust probe.
        bench.write_text(f'#!/bin/bash\nbash "{GUARD}" check --json\nrc=$?\nexit $rc\n')
        proc = _guard("run", "--tag", "nest", "--", "bash", str(bench), env=self.env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        check = json.loads(
            [line for line in proc.stdout.splitlines() if line.startswith('{"ok"')][0])
        self.assertTrue(check["ok"])
        self.assertIsNone(check["busy"])
        self.assertFalse(self.lock.exists(), "run must release its lock")

    def test_check_refuses_a_lock_held_by_an_unrelated_process(self):
        owner = self._foreign_lock()
        proc = _guard("check", "--json", env=self.env)
        self.assertEqual(proc.returncode, 3, proc.stderr)
        record = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertIn(f"pid {owner.pid}", record["busy"])

    def test_second_run_is_refused_while_the_first_holds_the_lock(self):
        first = subprocess.Popen(
            ["bash", str(GUARD), "run", "--tag", "first", "--", "sleep", "30"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=self.env,
            start_new_session=True)
        self.children.append(first)
        wait_for(self.lock / "owner")
        second = _guard("run", "--tag", "second", "--", "true", env=self.env)
        self.assertEqual(second.returncode, 3, second.stderr)
        self.assertIn("refusing", second.stderr)

    def test_forced_run_leaves_another_owners_lock_alone(self):
        owner = self._foreign_lock()
        before = (self.lock / "owner").read_text()
        proc = _guard("run", "--force", "--tag", "forced", "--", "true", env=self.env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(self.lock.exists(), "the live owner's lock was removed")
        self.assertEqual((self.lock / "owner").read_text(), before)
        self.assertIn("pid %d" % owner.pid, proc.stdout + proc.stderr)

    def test_forced_run_with_a_free_lock_takes_and_releases_it(self):
        proc = _guard("run", "--force", "--tag", "forced", "--", "true", env=self.env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertFalse(self.lock.exists())

    def test_python_model_server_is_detected_and_can_be_allowed(self):
        server, port = fake_server(self.tmp)
        self.children.append(server)
        refused = _guard("check", "--json", env=self.env)
        self.assertEqual(refused.returncode, 3, refused.stderr)
        self.assertIn("python model process", refused.stdout)
        by_port = _guard("check", "--json", "--allow-port", str(port), env=self.env)
        self.assertEqual(by_port.returncode, 0, by_port.stderr)
        by_pid = _guard("check", "--json", "--allow-pid", str(server.pid), env=self.env)
        self.assertEqual(by_pid.returncode, 0, by_pid.stderr)

    def test_a_shell_started_server_is_not_hidden_from_run(self):
        # The caller's children are not the caller: a server started from the
        # same shell must still stop a bench started there.
        server, _ = fake_server(self.tmp)
        self.children.append(server)
        proc = _guard("run", "--", "true", env=self.env)
        self.assertEqual(proc.returncode, 3, proc.stderr)


class GuardPython(unittest.TestCase):
    def test_server_ports_come_from_the_runner_command(self):
        sys.path.insert(0, str(ROOT / "tools"))
        try:
            import bench_guard
        finally:
            sys.path.pop(0)
        cmd = ("python3 runner.py --base-url http://127.0.0.1:9000 "
               "--reference-file ref.json --url=http://localhost:9100/v1")
        self.assertEqual(bench_guard.server_ports(cmd), [9000, 9100])
        self.assertEqual(bench_guard.server_ports(cmd, [9000, 7]), [9000, 7, 9100])
        self.assertEqual(bench_guard.server_ports("python3 x.py --base-url nonsense"), [])
        self.assertEqual(bench_guard.server_ports(None), [])

    def test_swap_watch_joins_on_every_python(self):
        # Thread.join() calls Thread._stop() on Python 3.12 and earlier; an
        # attribute of that name holding an Event made stop() raise TypeError.
        sys.path.insert(0, str(ROOT / "tools"))
        spec = importlib.util.spec_from_file_location("http_bench_under_test", HTTP_BENCH)
        bench = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(bench)
        finally:
            sys.path.pop(0)
        bench.bench_guard.sample = lambda: {
            "swapouts": 0, "page_size": 16384, "gpu_util": None, "free_mb": None}
        watch = bench.SwapWatch(period=0.01)
        watch.start()
        time.sleep(0.05)
        watch.stop()
        self.assertFalse(watch.is_alive())
        self.assertEqual(bench.swapouts(), 0)
        rss = bench.RssPeak(os.getpid(), period=0.01)
        rss.start()
        rss.stop()
        rss.join(timeout=2.0)
        self.assertFalse(rss.is_alive())


if __name__ == "__main__":
    unittest.main()
