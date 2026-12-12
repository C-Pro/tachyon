#!/usr/bin/env python3
"""Tests for sweep_arms.py with stub engine processes (no model, no GPU).

    python3 -m unittest discover -s bench/competitors -p 'test_*.py'

Each arm is a real subprocess (`stub_server.py`) started, polled, signalled
and stopped by the driver, so the lifecycle, the rotation, the guard hook and
the failure paths run end to end. The host guard is a stub script; the real
`tools/bench-guard.sh` is never run here, so these tests do not depend on what
else is running on the host and never touch its model lock.
"""

import contextlib
import io
import json
import os
import shutil
import socket
import stat
import sys
import tempfile
import threading
import unittest

import sweep_arms as sa

HERE = os.path.dirname(os.path.abspath(__file__))
STUB = os.path.join(HERE, "stub_server.py")


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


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


GUARD_OK = """#!/bin/sh
# stub: supports check
case "$1" in
  check|sample|run) ;;
esac
echo "$1" >> "$STUB_GUARD_LOG"
if [ -e "$STUB_GUARD_BUSY" ]; then
  echo '{"ok":false,"refusals":["model process 4242 is running"]}'
  exit 3
fi
if [ -n "$STUB_GUARD_REFUSE_AFTER" ] && [ "$(wc -l < "$STUB_GUARD_LOG")" -gt "$STUB_GUARD_REFUSE_AFTER" ]; then
  echo '{"ok":false,"refusals":["model lock held by other (pid 1)"]}'
  exit 3
fi
echo '{"ok":true,"forced":false,"refusals":[]}'
"""

GUARD_OLD = """#!/bin/sh
# the pre-check guard: runs a command under the lock
exec "$@"
"""


class SweepCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sweep-arms-test-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.events = os.path.join(self.tmp, "events.log")
        self.out = os.path.join(self.tmp, "out")
        self.guard_log = os.path.join(self.tmp, "guard.log")
        self.busy = os.path.join(self.tmp, "busy")
        open(self.guard_log, "w").close()
        os.environ["STUB_GUARD_LOG"] = self.guard_log
        os.environ["STUB_GUARD_BUSY"] = self.busy
        os.environ["STUB_GUARD_REFUSE_AFTER"] = ""
        self.addCleanup(os.environ.pop, "STUB_GUARD_LOG", None)
        self.addCleanup(os.environ.pop, "STUB_GUARD_BUSY", None)
        self.addCleanup(os.environ.pop, "STUB_GUARD_REFUSE_AFTER", None)
        self.guard = self.script("guard.sh", GUARD_OK)

    def script(self, name, text):
        path = os.path.join(self.tmp, name)
        with open(path, "w") as f:
            f.write(text)
        os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)
        return path

    def arm(self, name, *extra, **spec):
        port = free_port()
        cmd = [sys.executable, STUB, "--port", "{port}", "--name", name,
               "--events", self.events] + list(extra)
        base = {"name": name, "command": " ".join(cmd),
                "base_url": f"http://127.0.0.1:{port}/v1", "prime": True,
                "ready_timeout_s": 20, "stop_grace_s": 5}
        base.update(spec)
        return base, port

    def write_arms(self, *arms):
        path = os.path.join(self.tmp, "arms.json")
        with open(path, "w") as f:
            json.dump({"model": "stub", "arms": list(arms)}, f)
        return path

    def run_sweep(self, arms_path, *args, guard=None):
        argv = ["--arms", arms_path, "--out", self.out, "--settle-s", "0",
                "--concurrency", "1,2", "--sweep-tokens", "4", "--rounds", "2",
                "--allow-short", "--guard", guard or self.guard] + list(args)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = sa.main(argv)
        return code, out.getvalue()

    def event_lines(self):
        if not os.path.exists(self.events):
            return []
        with open(self.events) as f:
            return [line.split() for line in f if line.strip()]

    def report(self):
        with open(os.path.join(self.out, "sweep.json")) as f:
            return json.load(f)


class RotationTest(unittest.TestCase):
    def test_two_arms_run_abba(self):
        self.assertEqual(sa.schedule(["a", "b"], 4),
                         [["a", "b"], ["b", "a"], ["b", "a"], ["a", "b"]])

    def test_every_position_is_balanced_over_two_n_rounds(self):
        for n in (1, 2, 3, 4, 5):
            names = [chr(97 + i) for i in range(n)]
            order = sa.schedule(names, 2 * n)
            self.assertTrue(sa.is_balanced(order), (n, order))
            self.assertEqual({tuple(sorted(o)) for o in order}, {tuple(names)})

    def test_unbalanced_schedules_are_reported(self):
        self.assertFalse(sa.is_balanced(sa.schedule(["a", "b", "c"], 2)))
        self.assertTrue(sa.is_balanced(sa.schedule(["a", "b", "c"], 6)))

    def test_levels_rotate_each_round(self):
        self.assertEqual(sa.rotate_levels([1, 2, 4, 8], 0), [1, 2, 4, 8])
        self.assertEqual(sa.rotate_levels([1, 2, 4, 8], 1), [2, 4, 8, 1])
        self.assertEqual(sa.rotate_levels([1, 2, 4, 8], 5), [2, 4, 8, 1])


class NonceTest(unittest.TestCase):
    def test_seeded_nonce_is_a_function_of_its_slot(self):
        n = sa.hb.nonce
        self.assertEqual(n("s", 1, 4, 2), n("s", 1, 4, 2))
        slots = {n("s", r, lv, k) for r in (0, 1) for lv in (1, 2) for k in range(2)}
        self.assertEqual(len(slots), 8)
        self.assertNotEqual(n("s", 1, 1, 0), n("t", 1, 1, 0))
        self.assertNotEqual(n(), n(), "without a seed every nonce is fresh")


class LifecycleTest(SweepCase):
    def test_arms_run_one_at_a_time_in_rotated_order(self):
        a, pa = self.arm("a")
        b, pb = self.arm("b")
        code, _ = self.run_sweep(self.write_arms(a, b), "--rounds", "4")
        self.assertEqual(code, 0)
        lifecycle = [(e[0], e[1]) for e in self.event_lines() if e[0] in ("start", "stop")]
        # Rounds: a b | b a | b a | a b; every start is followed by its own stop
        # before the next arm starts.
        expect = []
        for pair in (("a", "b"), ("b", "a"), ("b", "a"), ("a", "b")):
            for n in pair:
                expect += [("start", n), ("stop", n)]
        self.assertEqual(lifecycle, expect)
        self.assertFalse(sa.port_open("127.0.0.1", pa))
        self.assertFalse(sa.port_open("127.0.0.1", pb))
        rep = self.report()
        self.assertEqual(rep["order"], [["a", "b"], ["b", "a"], ["b", "a"], ["a", "b"]])
        self.assertEqual({n: rep["arms"][n]["rounds_done"] for n in "ab"}, {"a": 4, "b": 4})
        self.assertTrue(rep["position_balanced"])
        self.assertFalse(rep["claim_grade"], "4 rounds is below the 6 a claim needs")
        for n in "ab":
            self.assertEqual({s["concurrency"] for s in rep["arms"][n]["summary"]}, {1, 2})
            for s in rep["arms"][n]["summary"]:
                self.assertEqual(s["rounds"], 4)
                self.assertEqual(s["invalid_rounds"], 0)
        with open(os.path.join(self.out, "sweep.md")) as f:
            md = f.read()
        self.assertIn("## concurrency 1", md)
        self.assertIn("| a |", md)
        self.assertIn("| b |", md)
        self.assertIn("Not a measurement for a performance claim", md)

    def test_every_arm_gets_the_same_prompts(self):
        a, _ = self.arm("a")
        b, _ = self.arm("b")
        self.assertEqual(self.run_sweep(self.write_arms(a, b))[0], 0)
        prompts = {"a": [], "b": []}
        for e in self.event_lines():
            if e[0] == "chat" and e[3] and len(e) > 4:
                prompts[e[1]].append(e[4])
        # the 1-token priming request has no system message: its tail is empty
        pa, pb = sorted(p for p in prompts["a"] if p), sorted(p for p in prompts["b"] if p)
        self.assertTrue(pa)
        self.assertEqual(pa, pb)
        self.assertEqual(len(set(pa)), len(pa), "prompts must be unique inside an arm")

    def test_output_agreement_counts_equal_texts(self):
        a, _ = self.arm("a")
        b, _ = self.arm("b", "--variant", "other")
        self.assertEqual(self.run_sweep(self.write_arms(a, b))[0], 0)
        agree = self.report()["output_agreement"]["b"]
        self.assertEqual(agree["1"][0], 0)
        self.assertGreater(agree["1"][1], 0)
        a2, _ = self.arm("a")
        b2, _ = self.arm("b")
        shutil.rmtree(self.out)
        self.assertEqual(self.run_sweep(self.write_arms(a2, b2))[0], 0)
        same = self.report()["output_agreement"]["b"]["2"]
        self.assertEqual(same[0], same[1])

    def test_arm_port_and_env_are_expanded_and_secrets_redacted(self):
        os.environ["SWEEP_TEST_DIR"] = "/models/x"
        self.addCleanup(os.environ.pop, "SWEEP_TEST_DIR", None)
        a, port = self.arm("a", "--tokens", "4", env={"MY_API_KEY": "s3cret",
                                                        "KNOB": "${SWEEP_TEST_DIR}/y"})
        self.assertEqual(self.run_sweep(self.write_arms(a), "--rounds", "1")[0], 0)
        arm = self.report()["arms"]["a"]
        self.assertIn(str(port), arm["argv"])
        self.assertEqual(arm["env"], {"MY_API_KEY": "<redacted>", "KNOB": "/models/x/y"})
        with open(os.path.join(self.out, "sweep.json")) as f:
            self.assertNotIn("s3cret", f.read())

    def test_dry_run_starts_nothing(self):
        a, _ = self.arm("a")
        b, _ = self.arm("b")
        code, out = self.run_sweep(self.write_arms(a, b), "--dry-run", "--rounds", "4")
        self.assertEqual(code, 0)
        self.assertIn("round 2: b -> a", out)
        self.assertIn("position balanced: True", out)
        self.assertEqual(self.event_lines(), [])


class GuardTest(SweepCase):
    def test_busy_host_refuses_before_any_arm_starts(self):
        open(self.busy, "w").close()
        a, _ = self.arm("a")
        code, out = self.run_sweep(self.write_arms(a))
        self.assertEqual(code, 3)
        self.assertEqual(self.event_lines(), [], "no arm may start on a busy host")
        rep = self.report()
        self.assertIn("host guard refused", rep["aborted"])
        self.assertIn("model process 4242", rep["aborted"])
        self.assertFalse(rep["claim_grade"])

    def test_host_that_turns_busy_between_arms_stops_the_sweep(self):
        a, _ = self.arm("a")
        b, _ = self.arm("b")
        os.environ["STUB_GUARD_REFUSE_AFTER"] = "1"  # first check passes, second refuses
        code, _ = self.run_sweep(self.write_arms(a, b))
        self.assertEqual(code, 3)
        starts = [e[1] for e in self.event_lines() if e[0] == "start"]
        self.assertEqual(starts, ["a"])
        stops = [e[1] for e in self.event_lines() if e[0] == "stop"]
        self.assertEqual(stops, ["a"])
        rep = self.report()
        self.assertEqual(rep["arms"]["a"]["rounds_done"], 1)
        self.assertEqual(rep["arms"]["b"]["rounds_done"], 0)
        self.assertIn("model lock held", rep["aborted"])

    def test_guard_runs_before_every_arm_start(self):
        a, _ = self.arm("a")
        b, _ = self.arm("b")
        self.assertEqual(self.run_sweep(self.write_arms(a, b))[0], 0)
        with open(self.guard_log) as f:
            self.assertEqual(f.read().split(), ["check"] * 4)
        self.assertEqual(self.report()["guard"]["modes"], ["check"])

    def test_guard_without_check_mode_is_recorded_as_start_only(self):
        old = self.script("old-guard.sh", GUARD_OLD)
        a, _ = self.arm("a")
        code, _ = self.run_sweep(self.write_arms(a), guard=old)
        self.assertEqual(code, 0)
        self.assertEqual(self.report()["guard"]["modes"], ["start-only"])
        with open(os.path.join(self.out, "sweep.md")) as f:
            self.assertIn("no `check` mode", f.read())

    def test_missing_guard_script_refuses(self):
        a, _ = self.arm("a")
        code, _ = self.run_sweep(self.write_arms(a), guard=os.path.join(self.tmp, "nope.sh"))
        self.assertEqual(code, 3)
        self.assertEqual(self.event_lines(), [])


class FailureTest(SweepCase):
    def test_arm_that_never_answers_is_killed_and_reported(self):
        a, port = self.arm("a", "--never-bind", ready_timeout_s=1.5)
        code, _ = self.run_sweep(self.write_arms(a))
        self.assertEqual(code, 4)
        self.assertIn("not ready after", self.report()["aborted"])
        self.assertIn("stop", [e[0] for e in self.event_lines()])
        self.assertFalse(sa.port_open("127.0.0.1", port))

    def test_arm_that_exits_during_start_is_reported_with_its_code(self):
        a, _ = self.arm("a", "--exit-code", "3")
        code, _ = self.run_sweep(self.write_arms(a))
        self.assertEqual(code, 4)
        self.assertIn("exited with 3 before it was ready", self.report()["aborted"])

    def test_arm_that_dies_in_a_round_stops_the_sweep(self):
        a, _ = self.arm("a", "--crash-on-chat", prime=False)
        b, _ = self.arm("b")
        code, _ = self.run_sweep(self.write_arms(a, b))
        self.assertEqual(code, 4)
        self.assertIn("during the round", self.report()["aborted"])
        self.assertNotIn("b", [e[1] for e in self.event_lines() if e[0] == "start"])

    def test_stray_server_on_an_arm_port_is_not_measured(self):
        a, port = self.arm("a")
        stray = socket.socket()
        stray.bind(("127.0.0.1", port))
        stray.listen(1)
        self.addCleanup(stray.close)
        code, _ = self.run_sweep(self.write_arms(a))
        self.assertEqual(code, 4)
        self.assertIn("already answers", self.report()["aborted"])
        self.assertEqual(self.event_lines(), [])

    def test_sigterm_is_escalated_to_sigkill(self):
        a, port = self.arm("a", "--ignore-term", stop_grace_s=1)
        code, _ = self.run_sweep(self.write_arms(a), "--rounds", "1")
        self.assertEqual(code, 0)
        kinds = [e[0] for e in self.event_lines()]
        self.assertIn("term", kinds)
        self.assertNotIn("stop", kinds, "the stub ignores SIGTERM, only SIGKILL ends it")
        self.assertFalse(sa.port_open("127.0.0.1", port))

    def test_interrupt_stops_the_running_arm(self):
        a, port = self.arm("a", "--tokens", "4")
        args = sa.argparse.Namespace(
            out=self.out, label="sweep", rounds=2, levels=[1], sweep_tokens=4, nonce_seed="s",
            plan_mb=0, force=False, guard=self.guard, settle_s=0)
        arms = sa.load_arms(self.write_arms(a))
        orig = sa.run_bench

        def boom(*a_, **k_):
            raise KeyboardInterrupt

        sa.run_bench = boom
        self.addCleanup(setattr, sa, "run_bench", orig)
        report, code = sa.run_sweep(args, arms)
        self.assertEqual(code, 130)
        self.assertEqual(report["aborted"], "interrupted")
        self.assertFalse(sa.port_open("127.0.0.1", port))
        self.assertIn("stop", [e[0] for e in self.event_lines()])


class ArgsTest(SweepCase):
    def test_a_claim_needs_at_least_six_rounds(self):
        a, _ = self.arm("a")
        argv = ["--arms", self.write_arms(a), "--out", self.out, "--guard", self.guard,
                "--rounds", "4"]
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            sa.main(argv)

    def test_two_arms_need_an_even_round_count(self):
        a, _ = self.arm("a")
        b, _ = self.arm("b")
        argv = ["--arms", self.write_arms(a, b), "--out", self.out, "--guard", self.guard,
                "--rounds", "7"]
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            sa.main(argv)

    def test_arm_file_checks(self):
        a, _ = self.arm("a")
        with self.assertRaises(ValueError):  # duplicate name
            sa.load_arms(self.write_arms(a, dict(a, base_url=f"http://127.0.0.1:{free_port()}/v1")))
        with self.assertRaises(ValueError):  # duplicate port
            sa.load_arms(self.write_arms(a, dict(a, name="b")))
        with self.assertRaises(ValueError):  # not loopback
            sa.load_arms(self.write_arms(dict(a, base_url="http://10.0.0.5:9000/v1")))
        with self.assertRaises(ValueError):  # no model anywhere
            path = os.path.join(self.tmp, "nomodel.json")
            with open(path, "w") as f:
                json.dump({"arms": [a]}, f)
            sa.load_arms(path)

    def test_unset_environment_variable_is_a_usage_error(self):
        a, _ = self.arm("a", env={"X": "${SWEEP_TEST_UNSET_VAR}"})
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.run_sweep(self.write_arms(a))


class ShippedArmsTest(unittest.TestCase):
    ENV = {"TACHYON_CLI": "/bin/tachyon-cli", "MLX_LM_PYTHON": "/bin/python",
           "TACHYON_QWEN4_DIR": "/m/q", "OMLX_MODEL_DIR": "/m/o", "OMLX_BASE_PATH": "/m/b",
           "QWEN4_GGUF": "/m/q.gguf"}

    def test_shipped_arm_files_load_and_pass_valid_template_json(self):
        saved = {k: os.environ.get(k) for k in self.ENV}
        os.environ.update(self.ENV)
        self.addCleanup(lambda: [os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
                                 for k, v in saved.items()])
        for name in ("arms.qwen4.json", "arms.qwen4-llamacpp.json"):
            arms = sa.load_arms(os.path.join(HERE, name))
            self.assertEqual(arms[0].name, "tachyon")
            self.assertEqual([], [w for a in arms for w in a.unexpanded])
            for a in arms:
                self.assertTrue(any(str(a.port) in w for w in a.argv), a.name)
                for flag in ("--chat-template-args", "--chat-template-kwargs"):
                    if flag in a.argv:
                        value = json.loads(a.argv[a.argv.index(flag) + 1])
                        self.assertEqual(value, {"enable_thinking": False})


if __name__ == "__main__":
    unittest.main()
