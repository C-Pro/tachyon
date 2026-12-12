#!/usr/bin/env python3
"""Tests for bump.py and summarize.py --attest (fixtures only, no model).

    python3 -m unittest discover -s bench/mlx-versions -p 'test_*.py'
"""

import contextlib
import copy
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

import bump
import summarize

LIBMLX = {"a": {"sha256": ["aaaa"]}, "b": {"sha256": ["bbbb"]}}


def tree(version, extra=None):
    """A fake checkout: every pin file pinned at `version`."""
    files = {
        ".github/workflows/ci.yml": f'env:\n  MLX_VERSION: "{version}"\n',
        ".github/workflows/release.yml": f'env:\n  MLX_VERSION: "{version}"\n',
        ".github/workflows/fuzz.yml": f'env:\n  MLX_VERSION: "{version}"\n',
        "README.md": f"pip install mlx=={version}\n",
        "CONTRIBUTING.md": f"pip install mlx=={version}\n",
        "AGENTS.md": f".venv/bin/pip install mlx=={version}\n",
        "rust/README.md": f"pip install mlx=={version}\n",
    }
    files.update(extra or {})
    return files


def reader(files):
    return lambda path: files.get(path)


def good_attest(old="1.0.0", new="1.1.0", reps=6):
    with tempfile.TemporaryDirectory() as run_dir:
        summarize.write_fixture(run_dir, reps=reps, libmlx=LIBMLX, versions=(old, new))
        return summarize.build_attest(summarize.build_report(run_dir))


def with_report(files, attest, old="1.0.0", new="1.1.0", md=True):
    d = bump.report_dir(old, new)
    out = dict(files)
    out[f"{d}/attest.json"] = json.dumps(attest)
    if md:
        out[f"{d}/report.md"] = f"MLX {old} to {new}\n"
    return out


class Run:
    def __init__(self, base, head):
        self.summary, self.problems = bump.check(reader(base), reader(head), lambda p: p in head)


class PinTest(unittest.TestCase):
    def test_pin_patterns(self):
        self.assertEqual(bump.pins_in('MLX_VERSION: "0.32.5"\n'), ["0.32.5"])
        self.assertEqual(bump.pins_in("MLX_VERSION: 0.32.5"), ["0.32.5"])
        self.assertEqual(bump.pins_in("pip install mlx==0.32.5 mlx-lm"), ["0.32.5"])
        self.assertEqual(bump.pins_in("mlx-lm==0.32.3"), [])
        self.assertEqual(bump.pins_in("MLX 0.32.5 text"), [])

    def test_repository_pins_agree_today(self):
        pins = bump.read_pins(bump.fs_reader(bump.REPO))
        version, problems = bump.agreed_version(pins)
        self.assertEqual(problems, [])
        self.assertRegex(version, r"^\d+\.\d+\.\d+")
        self.assertEqual(set(pins), set(bump.PIN_FILES), "every pin file still carries its pin")


class CheckTest(unittest.TestCase):
    def test_unchanged_pin_needs_no_report(self):
        r = Run(tree("1.0.0"), tree("1.0.0"))
        self.assertEqual(r.problems, [])
        self.assertIn("unchanged", r.summary)

    def test_a_bump_without_a_report_fails(self):
        r = Run(tree("1.0.0"), tree("1.1.0"))
        self.assertEqual(len(r.problems), 2)
        self.assertIn("reports/mlx-1.0.0-to-1.1.0/attest.json is missing", r.problems[0])
        self.assertIn("Bumping MLX", r.problems[0])

    def test_a_bump_with_a_good_report_passes(self):
        head = with_report(tree("1.1.0"), good_attest())
        r = Run(tree("1.0.0"), head)
        self.assertEqual(r.problems, [])
        self.assertEqual(r.summary, "MLX bump 1.0.0 -> 1.1.0")

    def test_files_that_disagree_fail_even_without_a_bump(self):
        files = tree("1.0.0", {"README.md": "pip install mlx==0.9.0\n"})
        r = Run(tree("1.0.0"), files)
        self.assertIn("disagree", r.problems[0])
        self.assertIn("README.md: 0.9.0", r.problems[0])

    def test_partial_bump_fails_on_consistency_before_the_report(self):
        files = tree("1.1.0", {"AGENTS.md": ".venv/bin/pip install mlx==1.0.0\n"})
        r = Run(tree("1.0.0"), with_report(files, good_attest()))
        self.assertIn("disagree", r.problems[0])

    def test_workflow_without_a_pin_fails(self):
        files = tree("1.0.0", {".github/workflows/ci.yml": "env: {}\n"})
        r = Run(tree("1.0.0"), files)
        self.assertIn("no MLX_VERSION pin", r.problems[0])

    def test_unreadable_base_pin_fails_closed(self):
        r = Run({}, tree("1.0.0"))
        self.assertIn("cannot tell whether", r.problems[0])

    def test_report_for_another_pair_does_not_count(self):
        head = with_report(tree("1.1.0"), good_attest("0.9.0", "1.1.0"), old="0.9.0")
        r = Run(tree("1.0.0"), head)
        self.assertTrue(any("is missing" in p for p in r.problems))

    def test_report_must_mention_both_versions(self):
        head = with_report(tree("1.1.0"), good_attest())
        head[f"{bump.report_dir('1.0.0', '1.1.0')}/report.md"] = "nothing here\n"
        r = Run(tree("1.0.0"), head)
        self.assertTrue(any("does not mention both versions" in p for p in r.problems), r.problems)

    def test_broken_json_is_reported(self):
        head = with_report(tree("1.1.0"), {})
        head[f"{bump.report_dir('1.0.0', '1.1.0')}/attest.json"] = "{not json"
        r = Run(tree("1.0.0"), head)
        self.assertIn("is not JSON", r.problems[0])


class AttestTest(unittest.TestCase):
    def problems(self, mutate, **kw):
        a = copy.deepcopy(good_attest(**kw))
        mutate(a)
        return bump.validate_attest(a, "1.0.0", "1.1.0")

    def test_fixture_report_is_accepted(self):
        self.assertEqual(bump.validate_attest(good_attest(), "1.0.0", "1.1.0"), [])

    def test_attest_carries_deltas_and_host_time_and_no_paths(self):
        a = good_attest()
        self.assertAlmostEqual(a["workloads"]["decode-b1"]["step_ms"]["delta_pct"], -6.25)
        self.assertEqual(a["operations"]["decode-step"]["rows"][0]["total"]["baseline"]["n"], 6)
        text = json.dumps(a)
        for leak in ("/Users", "/home", "root", "uname"):
            self.assertNotIn(leak, text)

    def test_wrong_versions(self):
        p = bump.validate_attest(good_attest(), "0.9.0", "1.1.0")
        self.assertTrue(any("baseline MLX" in x for x in p))

    def test_same_library_for_both_arms_is_rejected(self):
        p = self.problems(lambda a: a["libmlx"]["b"].update(sha256=["aaaa"]))
        self.assertTrue(any("same libmlx" in x for x in p), p)

    def test_missing_libmlx_proof_is_rejected(self):
        p = self.problems(lambda a: a.update(libmlx={}))
        self.assertTrue(any("libmlx digests" in x for x in p), p)

    def test_too_few_repetitions(self):
        p = self.problems(lambda a: None, reps=4)
        self.assertTrue(any("protocol.reps" in x for x in p), p)
        self.assertTrue(any("sample(s), need 5" in x for x in p), p)
        self.assertTrue(any("per-operation host time" in x for x in p), p)

    def test_missing_step(self):
        p = self.problems(lambda a: a["workloads"].pop("decode-b8"))
        self.assertIn("no per-step delta for decode-b8", p)

    def test_tripwire_is_rejected(self):
        p = self.problems(lambda a: a.update(tripwires=["decode-b1: candidate token hash not stable"]))
        self.assertTrue(any("within-arm check failed" in x for x in p), p)

    def test_machine_must_be_named(self):
        p = self.problems(lambda a: a["host"].update(model=None))
        self.assertTrue(any("host.model" in x for x in p), p)

    def test_non_object(self):
        self.assertEqual(bump.validate_attest([], "1", "2"), ["attest.json is not a JSON object"])


class WriteAttestTest(unittest.TestCase):
    def test_summarize_writes_the_directory_the_check_expects(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = os.path.join(tmp, "run")
            os.makedirs(run)
            summarize.write_fixture(run, reps=6, libmlx=LIBMLX, versions=("1.0.0", "1.1.0"))
            out = summarize.write_attest(summarize.build_report(run), os.path.join(tmp, "att"))
            self.assertEqual(os.path.basename(out), "mlx-1.0.0-to-1.1.0")
            self.assertEqual(os.path.basename(out), os.path.basename(bump.report_dir("1.0.0", "1.1.0")))
            with open(os.path.join(out, "attest.json")) as f:
                self.assertEqual(bump.validate_attest(json.load(f), "1.0.0", "1.1.0"), [])
            with open(os.path.join(out, "report.md")) as f:
                self.assertIn("MLX 1.1.0", f.read())

    def test_odd_versions_do_not_name_a_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = os.path.join(tmp, "run")
            os.makedirs(run)
            summarize.write_fixture(run, versions=("../x", "2"))
            with self.assertRaises(SystemExit):
                summarize.write_attest(summarize.build_report(run), tmp)


class GitTest(unittest.TestCase):
    """The CLI against a real throwaway repository."""

    def git(self, *args):
        subprocess.run(["git", "-C", self.repo, "-c", "user.email=t@t", "-c", "user.name=t",
                        *args], check=True, capture_output=True)

    def write(self, files):
        for path, text in files.items():
            full = os.path.join(self.repo, path)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w") as f:
                f.write(text)

    def setUp(self):
        self.repo = tempfile.mkdtemp(prefix="bump-test-")
        self.addCleanup(shutil.rmtree, self.repo, True)
        self.git("init", "-q")
        self.write(tree("1.0.0"))
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "base")
        self.base = subprocess.run(["git", "-C", self.repo, "rev-parse", "HEAD"],
                                   capture_output=True, text=True).stdout.strip()

    def run_cli(self, *argv, actions=False):
        # Under GitHub Actions bump.py prints `::error::` annotations instead
        # of `FAIL` lines; pin the mode so the test reads the same anywhere.
        env = {k: v for k, v in os.environ.items() if k != "GITHUB_ACTIONS"}
        if actions:
            env["GITHUB_ACTIONS"] = "true"
        out = io.StringIO()
        with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stdout(out):
            code = bump.main(["check", "--repo", self.repo, "--base", self.base, *argv])
        return code, out.getvalue()

    def test_bump_without_and_with_report(self):
        self.write(tree("1.1.0"))
        code, out = self.run_cli()
        self.assertEqual(code, 1, out)
        self.assertIn("FAIL", out)
        code, out = self.run_cli(actions=True)
        self.assertEqual(code, 1, out)
        self.assertIn("::error::", out)
        d = bump.report_dir("1.0.0", "1.1.0")
        self.write({f"{d}/attest.json": json.dumps(good_attest()), f"{d}/report.md": "1.0.0 1.1.0\n"})
        code, out = self.run_cli()
        self.assertEqual(code, 0, out)

    def test_hostile_base_is_refused(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            bump.main(["check", "--repo", self.repo, "--base", "$(touch x)"])


if __name__ == "__main__":
    unittest.main()
