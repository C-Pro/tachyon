"""Self-tests for the quality harness.

Run: python3 -m unittest discover -s harness/quality/tests -p 'test_*.py' -v
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

# A test never looks at the host's real model lock or at what else runs on it:
# every subprocess below inherits a lock of its own and no process matches.
os.environ["GUARD_LOCK_DIR"] = os.path.join(
    tempfile.mkdtemp(prefix="guardtest-"), "lock")
os.environ["GUARD_PROC_NAMES"] = ""
os.environ["GUARD_PY_MODULE"] = "guardtest_none"

ROOT = Path(__file__).resolve().parents[1]
RUN_PATH = ROOT / "run.py"
SCHEMA_PATH = ROOT / "schema.json"
DEFAULT_FIXTURE = ROOT / "fixtures" / "dryrun.json"
FAILING_FIXTURE = ROOT / "fixtures" / "failing.json"
FAKE_RUNNER = ROOT / "fixtures" / "fake_runner.py"

_spec = importlib.util.spec_from_file_location("quality_run", RUN_PATH)
assert _spec is not None and _spec.loader is not None
quality = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(quality)


# --------------------------------------------------------------------------- #
# minimal JSON Schema check (no external dependency)
# --------------------------------------------------------------------------- #


def schema_errors(instance, schema, root=None, path="$"):
    root = root if root is not None else schema
    errors = []
    if "$ref" in schema:
        ref = schema["$ref"]
        if not ref.startswith("#/$defs/"):
            return [f"{path}: unsupported $ref {ref}"]
        return schema_errors(instance, root["$defs"][ref.split("/")[-1]], root, path)
    if "const" in schema and instance != schema["const"]:
        errors.append(f"{path}: expected const {schema['const']!r}")
    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: expected one of {schema['enum']!r}")
    expected = schema.get("type")
    if expected is not None:
        kinds = expected if isinstance(expected, list) else [expected]
        def is_kind(kind):
            if kind == "null":
                return instance is None
            if kind == "boolean":
                return isinstance(instance, bool)
            if kind == "integer":
                return isinstance(instance, int) and not isinstance(instance, bool)
            if kind == "number":
                return isinstance(instance, (int, float)) and not isinstance(instance, bool)
            if kind == "string":
                return isinstance(instance, str)
            if kind == "array":
                return isinstance(instance, list)
            if kind == "object":
                return isinstance(instance, dict)
            return False
        if not any(is_kind(kind) for kind in kinds):
            errors.append(f"{path}: expected {expected}, got {type(instance).__name__}")
            return errors
    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if isinstance(instance, float) and not math.isfinite(instance):
            errors.append(f"{path}: non-finite number")
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: below minimum")
        if "exclusiveMinimum" in schema and instance <= schema["exclusiveMinimum"]:
            errors.append(f"{path}: not above exclusiveMinimum")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: above maximum")
    if isinstance(instance, dict):
        for key in schema.get("required", []):
            if key not in instance:
                errors.append(f"{path}: missing {key!r}")
        properties = schema.get("properties", {})
        for key, value in instance.items():
            if key in properties:
                errors.extend(schema_errors(value, properties[key], root, f"{path}.{key}"))
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}: unexpected key {key!r}")
            elif isinstance(schema.get("additionalProperties"), dict):
                errors.extend(
                    schema_errors(value, schema["additionalProperties"], root, f"{path}.{key}")
                )
    if isinstance(instance, list):
        if len(instance) < schema.get("minItems", 0):
            errors.append(f"{path}: fewer than minItems")
        if "items" in schema:
            for i, value in enumerate(instance):
                errors.extend(schema_errors(value, schema["items"], root, f"{path}[{i}]"))
    return errors


# A python process whose script is named like a model server (the guard's
# GUARD_PY_MODULE is pointed at the fake name), listening on a local port.
FAKE_SERVER = (
    "import socket, sys, time\n"
    "s = socket.socket(); s.bind(('127.0.0.1', 0)); s.listen(1)\n"
    "print(s.getsockname()[1], flush=True)\n"
    "time.sleep(60)\n"
)


class _FakeModelServer:
    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "guardtest_model.server"
        script.write_text(FAKE_SERVER)
        self.proc = subprocess.Popen([sys.executable, str(script)],
                                     stdout=subprocess.PIPE, text=True)
        self.port = int(self.proc.stdout.readline())
        self.env = {
            "GUARD_LOCK_DIR": str(Path(self.tmp.name) / "lock"),
            "GUARD_PROC_NAMES": "",
            "GUARD_PY_MODULE": "guardtest_model",
        }
        return self

    def __exit__(self, *exc):
        self.proc.kill()
        self.proc.wait()
        self.proc.stdout.close()
        self.tmp.cleanup()


def _fixture_baseline(directory):
    """A --baseline file holding the dry-run fixture's baseline block."""
    path = Path(directory) / "baseline.json"
    path.write_text(json.dumps(json.loads(DEFAULT_FIXTURE.read_text())["baseline"]))
    return str(path)


def _cli(*args, env=None, timeout=120):
    child_env = os.environ.copy()
    child_env.pop("TACHYON_RUN_QWEN4", None)
    if env:
        child_env.update(env)
    return subprocess.run(
        [sys.executable, str(RUN_PATH), *args],
        capture_output=True, text=True, timeout=timeout, env=child_env,
        cwd=str(ROOT.parent.parent),
    )


class QualityDryRun(unittest.TestCase):
    def test_dry_run_exits_zero_schema_valid(self):
        proc = _cli("--dry-run")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(quality.validate_report(report), [])
        schema = json.loads(SCHEMA_PATH.read_text())
        self.assertEqual(schema_errors(report, schema), [])
        self.assertEqual(report["schema"], "tachyon-quality/1")
        self.assertTrue(report["simulated"])
        self.assertFalse(report["gate"])
        self.assertTrue(report["ok"])
        self.assertEqual([row["context_tokens"] for row in report["kld"]["contexts"]],
                         [16384, 32768, 65536])
        self.assertTrue(all(row["ok"] for row in report["kld"]["contexts"]))
        self.assertEqual(set(report["tasks"]), {"gsm8k", "ceval"})
        self.assertFalse(report["guard"]["checked"])
        self.assertEqual(report["guard"]["samples"], [])

    def test_out_and_validate_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.json"
            proc = _cli("--dry-run", "--out", str(out))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(out.exists())
            check = _cli("--validate", str(out))
            self.assertEqual(check.returncode, 0, check.stderr)
            payload = json.loads(check.stdout)
            self.assertTrue(payload["ok"])
            self.assertTrue(payload["assertions_ok"])

    def test_runner_protocol_with_fake_child(self):
        # The fake child owns no model; --force keeps the test independent of
        # whatever else runs on the host and records the override.
        with tempfile.TemporaryDirectory() as tmp:
            proc = _cli("--runner-cmd", f"{sys.executable} {FAKE_RUNNER}",
                        "--baseline", _fixture_baseline(tmp), "--force")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(quality.validate_report(report), [])
        self.assertEqual(schema_errors(report, json.loads(SCHEMA_PATH.read_text())), [])
        self.assertEqual(report["mode"], "runner")
        self.assertFalse(report["simulated"])
        self.assertTrue(report["ok"])
        self.assertEqual(report["env"]["model"], "/tmp/fake")
        # A fixture backend cannot produce a real-model gate.
        self.assertFalse(report["gate"])
        self.assertTrue(report["guard"]["checked"])
        self.assertTrue(report["guard"]["forced"])
        self.assertIn("env.model_sha256", report["env"]["self_attested"])
        self.assertEqual(report["env"]["family"], "qwen4")
        self.assertEqual(report["kld"]["reference"], "fake reference")
        # The fake child hashes each prompt differently, as a real model does;
        # only repeats of one request are compared, so this stays stable.
        det = report["determinism"]
        self.assertTrue(det["stable"])
        self.assertEqual(sorted(det["groups"]),
                         ["canary:16384", "canary:32768", "canary:65536"])
        self.assertTrue(all(len(set(g)) == 1 and len(g) == 2
                            for g in det["groups"].values()))
        self.assertGreater(len(set(det["token_hashes"])), 1)
        self.assertEqual([row["prompt_tokens"] for row in report["kld"]["contexts"]],
                         [16384, 32768, 65536])

    def test_runner_without_baseline_is_not_ok(self):
        proc = _cli("--runner-cmd", f"{sys.executable} {FAKE_RUNNER}", "--force")
        self.assertEqual(proc.returncode, 1, proc.stderr)
        report = json.loads(proc.stdout)
        by_name = {item["name"]: item for item in report["assertions"]}
        self.assertFalse(by_name["baselines_present"]["ok"])
        self.assertFalse(by_name["ruler_no_regression"]["ok"])
        self.assertFalse(by_name["task_no_regression"]["ok"])
        self.assertFalse(report["gate"])

    def test_runner_repeat_mismatch_fails_determinism(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = _cli("--runner-cmd", f"{sys.executable} {FAKE_RUNNER}",
                        "--baseline", _fixture_baseline(tmp), "--force",
                        env={"FAKE_RUNNER_NONDET": "1"})
        self.assertEqual(proc.returncode, 1, proc.stderr)
        report = json.loads(proc.stdout)
        by_name = {item["name"]: item for item in report["assertions"]}
        self.assertFalse(by_name["token_hash_stable"]["ok"])
        self.assertEqual(len(report["determinism"]["mismatched"]), 3)

    def test_runner_messages_carry_seed_and_stream(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "messages.jsonl"
            proc = _cli("--runner-cmd", f"{sys.executable} {FAKE_RUNNER}",
                        "--baseline", _fixture_baseline(tmp), "--force",
                        env={"FAKE_RUNNER_LOG": str(log)})
            self.assertEqual(proc.returncode, 0, proc.stderr)
            messages = [json.loads(line) for line in log.read_text().splitlines()]
            requests = [m for m in messages if m.get("type") in
                        ("kld", "ruler", "task", "determinism")]
            self.assertEqual(len(requests), 11)
            for message in requests:
                self.assertEqual(message["seed"], 1234)
                self.assertTrue(message["stream"].split(":")[0] in
                                ("kld", "ruler", "task", "determinism"))

    def test_markdown_is_marked_simulated(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.json"
            markdown = Path(tmp) / "report.md"
            proc = _cli("--dry-run", "--out", str(out),
                        "--markdown", str(markdown))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            text = markdown.read_text()
            self.assertIn("SIMULATED", text)
            self.assertIn("not a model result", text)
            self.assertIn("gate: **False**", text)
            self.assertNotIn("Gate on", text)
            self.assertIn("## KLD", text)
            self.assertIn("## RULER", text)
            self.assertIn("## Assertions", text)

    def test_out_derives_markdown_and_render_is_stable(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.json"
            proc = _cli("--dry-run", "--out", str(out))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            derived = out.with_suffix(".md")
            self.assertTrue(derived.exists())
            report = json.loads(out.read_text())
            first = quality.render_markdown(report)
            second = quality.render_markdown(report)
            self.assertEqual(first, second)
            self.assertEqual(derived.read_text(), first)

    def test_print_schema_matches_file(self):
        proc = _cli("--print-schema")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout), json.loads(SCHEMA_PATH.read_text()))

    def test_validate_rejects_corruption(self):
        report = json.loads(_cli("--dry-run").stdout)
        cases = []
        missing = copy.deepcopy(report)
        missing.pop("kld")
        cases.append(missing)
        bad_ok = copy.deepcopy(report)
        bad_ok["ok"] = False
        cases.append(bad_ok)
        nan_mean = copy.deepcopy(report)
        nan_mean["kld"]["contexts"][0]["mean"] = math.nan
        cases.append(nan_mean)
        inconsistent = copy.deepcopy(report)
        inconsistent["kld"]["contexts"][0]["threshold"] = 0.0001
        cases.append(inconsistent)
        no_guard = copy.deepcopy(report)
        no_guard.pop("guard")
        cases.append(no_guard)
        schema = json.loads(SCHEMA_PATH.read_text())
        for case in cases:
            self.assertTrue(quality.validate_report(case))
        # Structural schema violations are a separate layer.
        for case in (missing, nan_mean):
            self.assertTrue(schema_errors(case, schema))


class QualityScoring(unittest.TestCase):
    def test_failure_fixture_scores(self):
        proc = _cli("--dry-run", "--fixture", str(FAILING_FIXTURE))
        self.assertEqual(proc.returncode, 1, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(quality.validate_report(report), [])
        self.assertFalse(report["ok"])
        self.assertFalse(report["kld"]["ok"])
        self.assertFalse(report["ruler"]["ok"])
        by_name = {item["name"]: item for item in report["assertions"]}
        self.assertFalse(by_name["kld_gate"]["ok"])
        self.assertFalse(by_name["ruler_no_regression"]["ok"])
        self.assertFalse(by_name["task_no_regression"]["ok"])
        self.assertFalse(report["tasks"]["gsm8k"]["ok"])
        self.assertGreater(report["tasks"]["gsm8k"]["drop_points"], 2.0)

    def test_missing_baseline_never_passes(self):
        row = quality.score_ruler_context(
            16384, {"vt": 1.0}, {}, ["vt"], 2.0)
        self.assertFalse(row["ok"])
        self.assertIsNone(row["drop_points"])
        task = quality.score_task("gsm8k", {"n": 4, "correct": 4}, None, 2.0)
        self.assertFalse(task["ok"])

    def test_gate_needs_every_baseline(self):
        args = quality.parse_args(["--runner-cmd", "x"])
        args.kv_quant, args.quant = "q8", "affine-4bit-g64"
        limits = quality.memory_limits(args)
        info = {"backend": "mlx", "family": "qwen4", "model": "m",
                "model_sha256": "a" * 64,
                "mlx_version": "0", "runner_cmd": "x", "limits_applied": True}
        ctx = args.contexts
        data = {
            "kld": {str(c): {"samples": [0.001], "requested": 1, "dropped": 0,
                             "diverged_at": None, "prompt_tokens": c}
                    for c in ctx},
            "ruler": {str(c): {"n": 1, "scores": {t: 1.0 for t in args.ruler_tasks}}
                      for c in ctx},
            "tasks": {t: {"n": 4, "correct": 4, "score": 1.0} for t in args.tasks},
            "determinism_groups": {"canary": [5, 5]},
        }
        full = {"ruler": {str(c): {t: 1.0 for t in args.ruler_tasks} for c in ctx},
                "tasks": {t: {"score": 1.0} for t in args.tasks}}
        real_swap = quality.swap_state
        quality.swap_state = lambda: (0, 0)
        try:
            with_base = quality.build_report(args, "runner", False, data, full,
                                             info, limits, ctx, args.ruler_tasks,
                                             quality.bench_guard.record(False))
            without = quality.build_report(args, "runner", False, data,
                                           {"ruler": {}, "tasks": {}}, info,
                                           limits, ctx, args.ruler_tasks,
                                           quality.bench_guard.record(False))
        finally:
            quality.swap_state = real_swap
        self.assertTrue(with_base["gate"], with_base["assertions"])
        self.assertTrue(with_base["ok"])
        self.assertFalse(without["gate"])
        self.assertFalse(without["ok"])

    def test_kld_prompt_length_and_support_are_checked(self):
        args = quality.parse_args(["--runner-cmd", "x", "--contexts", "1000"])
        args.kv_quant, args.quant = "q8", "affine-4bit-g64"
        limits = quality.memory_limits(args)
        info = {"backend": "mlx", "family": "qwen4", "model_sha256": "a" * 64,
                "limits_applied": True}
        base = {"ruler": {"1000": {t: 1.0 for t in args.ruler_tasks}},
                "tasks": {t: {"score": 1.0} for t in args.tasks}}

        def build(prompt_tokens, dropped):
            data = {
                "kld": {"1000": {"samples": [0.0001] * 3, "requested": 4,
                                 "dropped": dropped, "diverged_at": None,
                                 "prompt_tokens": prompt_tokens}},
                "ruler": {"1000": {"n": 1, "scores": {t: 1.0 for t in args.ruler_tasks}}},
                "tasks": {t: {"n": 4, "correct": 4, "score": 1.0} for t in args.tasks},
                "determinism_groups": {"canary": [5, 5]},
            }
            report = quality.build_report(args, "runner", False, data, base, info,
                                          limits, (1000,), args.ruler_tasks,
                                          quality.bench_guard.record(False))
            return {a["name"]: a["ok"] for a in report["assertions"]}

        self.assertTrue(build(1000, 0)["kld_prompt_tokens"])
        self.assertFalse(build(700, 0)["kld_prompt_tokens"])
        self.assertFalse(build(None, 0)["kld_prompt_tokens"])
        self.assertTrue(build(1000, 1)["kld_support"])
        self.assertFalse(build(1000, 3)["kld_support"])

    def _family_report(self, run_family, baseline_family):
        args = quality.parse_args(["--runner-cmd", "x"])
        args.kv_quant, args.quant = "none", "affine-8bit-g64"
        limits = quality.memory_limits(args)
        info = {"backend": "mlx", "family": run_family, "model_sha256": "a" * 64,
                "limits_applied": True, "reference": "torch bf16"}
        ctx = args.contexts
        data = {
            "kld": {str(c): {"samples": [0.001], "requested": 1, "dropped": 0,
                             "diverged_at": None, "prompt_tokens": c} for c in ctx},
            "ruler": {str(c): {"n": 1, "scores": {t: 1.0 for t in args.ruler_tasks}}
                      for c in ctx},
            "tasks": {t: {"n": 4, "correct": 4, "score": 1.0} for t in args.tasks},
            "determinism_groups": {"canary": [5, 5]},
        }
        base = {"ruler": {str(c): {t: 1.0 for t in args.ruler_tasks} for c in ctx},
                "tasks": {t: {"score": 1.0} for t in args.tasks},
                "family": baseline_family}
        real_swap = quality.swap_state
        quality.swap_state = lambda: (0, 0)
        try:
            return quality.build_report(args, "runner", False, data, base, info,
                                        limits, ctx, args.ruler_tasks,
                                        quality.bench_guard.record(False))
        finally:
            quality.swap_state = real_swap

    def test_gate_needs_a_family_and_a_baseline_of_the_same_family(self):
        ok = self._family_report("zaya", "zaya")
        self.assertTrue(ok["gate"], ok["assertions"])
        self.assertEqual(ok["env"]["family"], "zaya")
        self.assertEqual(ok["kld"]["reference"], "torch bf16")
        legacy = self._family_report("zaya", None)
        self.assertTrue(legacy["gate"])
        other = self._family_report("zaya", "qwen4")
        self.assertFalse(other["gate"])
        self.assertFalse(other["ok"])
        none = self._family_report(None, None)
        self.assertFalse(none["gate"])
        self.assertFalse(none["ok"])

    def test_runner_family_must_match_the_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = _fixture_baseline(tmp)
            good = _cli("--runner-cmd", f"{sys.executable} {FAKE_RUNNER}",
                        "--baseline", base, "--family", "zaya",
                        env={"FAKE_RUNNER_FAMILY": "zaya"})
            self.assertEqual(good.returncode, 0, good.stderr)
            report = json.loads(good.stdout)
            self.assertEqual(report["env"]["family"], "zaya")
            self.assertEqual(report["config"]["family"], "zaya")
            bad = _cli("--runner-cmd", f"{sys.executable} {FAKE_RUNNER}",
                       "--baseline", base, "--family", "qwen4",
                       env={"FAKE_RUNNER_FAMILY": "zaya"})
            self.assertEqual(bad.returncode, 2)
            self.assertIn("family", bad.stderr)

    def test_baseline_report_of_another_family_fails_the_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = _cli("--runner-cmd", f"{sys.executable} {FAKE_RUNNER}",
                         "--baseline", _fixture_baseline(tmp),
                         env={"FAKE_RUNNER_FAMILY": "zaya"})
            prior = Path(tmp) / "zaya.json"
            prior.write_text(first.stdout)
            same = _cli("--runner-cmd", f"{sys.executable} {FAKE_RUNNER}",
                        "--baseline", str(prior),
                        env={"FAKE_RUNNER_FAMILY": "zaya"})
            other = _cli("--runner-cmd", f"{sys.executable} {FAKE_RUNNER}",
                         "--baseline", str(prior),
                         env={"FAKE_RUNNER_FAMILY": "qwen4"})
        self.assertNotIn("baseline_same_family",
                         [a["name"] for a in json.loads(same.stdout)["assertions"]
                          if not a["ok"]])
        failed = [a["name"] for a in json.loads(other.stdout)["assertions"]
                  if not a["ok"]]
        self.assertIn("baseline_same_family", failed)
        self.assertEqual(other.returncode, 1)

    def test_threshold_boundary(self):
        at = quality.score_kld(65536, [0.02, 0.02], 0.02)
        self.assertTrue(at["ok"])
        above = quality.score_kld(65536, [0.020001], 0.02)
        self.assertFalse(above["ok"])
        small = quality.score_kld(16384, [0.005], 0.02)
        self.assertAlmostEqual(small["threshold"], 0.005)
        self.assertTrue(small["ok"])
        self.assertFalse(quality.score_kld(16384, [0.0051], 0.02)["ok"])

    def test_q4_audit_threshold(self):
        proc = _cli("--dry-run", "--kv-quant", "q4")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(report["config"]["kld_threshold_64k"], 0.04)
        self.assertTrue(report["kld"]["ok"])
        # The same numbers fail the q8 gate but pass the q4 audit.
        proc = _cli("--dry-run", "--kv-quant", "q4",
                    "--fixture", str(FAILING_FIXTURE))
        self.assertEqual(proc.returncode, 1)
        report = json.loads(proc.stdout)
        self.assertTrue(report["kld"]["ok"])
        self.assertFalse(report["ok"])

    def test_baseline_override_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline = Path(tmp) / "baseline.json"
            baseline.write_text(json.dumps({
                "ruler": {
                    "16384": {"niah_single_1": 1.0, "niah_multikey_1": 1.0,
                              "niah_multivalue": 1.0, "vt": 1.0, "qa_1": 1.0},
                    "32768": {"niah_single_1": 1.0, "niah_multikey_1": 1.0,
                              "niah_multivalue": 1.0, "vt": 1.0, "qa_1": 1.0},
                    "65536": {"niah_single_1": 1.0, "niah_multikey_1": 1.0,
                              "niah_multivalue": 1.0, "vt": 1.0, "qa_1": 1.0},
                },
                "tasks": {"gsm8k": {"score": 1.0}, "ceval": {"score": 1.0}},
            }))
            proc = _cli("--dry-run", "--baseline", str(baseline))
            self.assertEqual(proc.returncode, 1)
            report = json.loads(proc.stdout)
            self.assertFalse(report["ruler"]["ok"])
            self.assertFalse(report["tasks"]["gsm8k"]["ok"])

    def test_token_hash_instability_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = json.loads(DEFAULT_FIXTURE.read_text())
            fixture["token_hashes"] = [1, 2]
            path = Path(tmp) / "unstable.json"
            path.write_text(json.dumps(fixture))
            proc = _cli("--dry-run", "--fixture", str(path))
            self.assertEqual(proc.returncode, 1, proc.stderr)
            report = json.loads(proc.stdout)
            by_name = {item["name"]: item for item in report["assertions"]}
            self.assertFalse(by_name["token_hash_stable"]["ok"])
            self.assertFalse(report["ok"])


class QualityGuard(unittest.TestCase):
    def _run(self, server, *extra, base_url=True):
        url = f" --base-url http://127.0.0.1:{server.port}" if base_url else ""
        with tempfile.TemporaryDirectory() as tmp:
            return _cli("--runner-cmd", f"{sys.executable} {FAKE_RUNNER}{url}",
                        "--baseline", _fixture_baseline(tmp), *extra,
                        env=server.env)

    def test_documented_flow_passes_the_guard_without_force(self):
        # A server is up (the thing under test) and no --force: the guard must
        # recognise it from the runner command's --base-url, and the memory
        # plan is 0 for this client-only harness.
        with _FakeModelServer() as server:
            proc = self._run(server)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(proc.stdout)
            self.assertTrue(report["guard"]["checked"])
            self.assertFalse(report["guard"]["forced"])
            self.assertEqual(report["guard"]["plan_mb"], 0)
            self.assertEqual(report["guard"]["refusals"], [])

    def test_an_unnamed_model_server_is_refused(self):
        with _FakeModelServer() as server:
            proc = self._run(server, base_url=False)
            self.assertEqual(proc.returncode, 3, proc.stderr)
            self.assertIn("python model process", proc.stderr)

    def test_server_port_names_the_server_explicitly(self):
        with _FakeModelServer() as server:
            proc = self._run(server, "--server-port", str(server.port),
                             base_url=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertFalse(json.loads(proc.stdout)["guard"]["forced"])


class QualitySafety(unittest.TestCase):
    def test_env_guard(self):
        proc = _cli("--dry-run", env={"TACHYON_RUN_QWEN4": "1"})
        self.assertEqual(proc.returncode, 2)
        self.assertIn("refusing", proc.stderr)

    def test_qwen4_runner_refused(self):
        proc = _cli("--runner-cmd", "echo qwen4")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("refusing", proc.stderr)

    def test_large_model_opt_in(self):
        cmd = f"{sys.executable} {FAKE_RUNNER} qwen4"
        refused = _cli("--runner-cmd", cmd)
        self.assertEqual(refused.returncode, 2)
        self.assertIn("--allow-large-model", refused.stderr)
        with tempfile.TemporaryDirectory() as tmp:
            opted = _cli("--runner-cmd", cmd, "--allow-large-model", "--force",
                         "--baseline", _fixture_baseline(tmp),
                         env={"TACHYON_RUN_QWEN4": "1"})
        self.assertEqual(opted.returncode, 0, opted.stderr)
        report = json.loads(opted.stdout)
        self.assertFalse(report["gate"])

    def test_missing_context_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = json.loads(DEFAULT_FIXTURE.read_text())
            fixture["kld"].pop("65536")
            path = Path(tmp) / "short.json"
            path.write_text(json.dumps(fixture))
            proc = _cli("--dry-run", "--fixture", str(path))
            self.assertEqual(proc.returncode, 2)
            self.assertIn("65536", proc.stderr)

    def test_no_mode_is_an_error(self):
        proc = _cli()
        self.assertEqual(proc.returncode, 2)
        self.assertIn("--dry-run", proc.stderr)


if __name__ == "__main__":
    unittest.main()
