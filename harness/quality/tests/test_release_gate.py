"""Release gate: a claimed family needs real, passing quality and soak reports.

Run: python3 -m unittest discover -s harness/quality/tests -p 'test_*.py' -v
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "release_gate.py"
QUALITY_RUN = ROOT / "run.py"
SOAK_RUN = ROOT.parent / "soak" / "run.py"
SHA = "a" * 64


def _dry(script: Path, *args: str) -> dict:
    done = subprocess.run([sys.executable, str(script), "--dry-run", *args],
                          capture_output=True, text=True, timeout=120,
                          cwd=str(ROOT.parent.parent))
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _real(report: dict, family: str, **env) -> dict:
    """A dry-run report edited into the shape of a passing real run."""
    report = json.loads(json.dumps(report))
    report.update(simulated=False, gate=True, ok=True, mode="runner")
    report["env"].update(family=family, model_sha256=SHA, backend="mlx", **env)
    for item in report["assertions"]:
        item["ok"] = True
    return report


class ReleaseGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.quality = _dry(QUALITY_RUN, "--quiet")
        cls.soak = _dry(SOAK_RUN, "--quiet", "--duration-s", "20", "--bucket-s", "10")

    def _run(self, directory, claims="zaya", *extra):
        return subprocess.run(
            [sys.executable, str(GATE), "--claims", claims,
             "--reports", directory, *extra],
            capture_output=True, text=True, timeout=60)

    def _write(self, directory, family, quality=None, soak=None):
        directory = Path(directory)
        if quality is not None:
            (directory / f"quality-{family}.json").write_text(json.dumps(quality))
        if soak is not None:
            (directory / f"soak-{family}.json").write_text(json.dumps(soak))

    def test_passes_with_real_reports_of_the_family(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write(tmp, "zaya", _real(self.quality, "zaya"),
                        _real(self.soak, "zaya"))
            done = self._run(tmp)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_every_claimed_family_needs_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write(tmp, "zaya", _real(self.quality, "zaya"),
                        _real(self.soak, "zaya"))
            done = self._run(tmp, "zaya,qwen4")
        self.assertEqual(done.returncode, 1)
        self.assertIn("FAIL qwen4", done.stdout)
        self.assertIn("ok   zaya", done.stdout)

    def test_refuses_simulated_ungated_and_wrong_family(self):
        cases = {
            "simulated": (self.quality, self.soak),
            "gate is false": (dict(_real(self.quality, "zaya"), gate=False),
                              _real(self.soak, "zaya")),
            "env.family": (_real(self.quality, "qwen4"), _real(self.soak, "zaya")),
        }
        for needle, (quality, soak) in cases.items():
            with tempfile.TemporaryDirectory() as tmp:
                self._write(tmp, "zaya", quality, soak)
                done = self._run(tmp)
            self.assertEqual(done.returncode, 1, needle)
            self.assertIn(needle, done.stdout)

    def test_refuses_different_checkpoints_and_missing_contexts(self):
        other = _real(self.soak, "zaya")
        other["env"]["model_sha256"] = "b" * 64
        with tempfile.TemporaryDirectory() as tmp:
            self._write(tmp, "zaya", _real(self.quality, "zaya"), other)
            done = self._run(tmp)
        self.assertEqual(done.returncode, 1)
        self.assertIn("different checkpoints", done.stdout)
        with tempfile.TemporaryDirectory() as tmp:
            self._write(tmp, "zaya", _real(self.quality, "zaya"),
                        _real(self.soak, "zaya"))
            done = self._run(tmp, "zaya", "--contexts", "16384,131072")
        self.assertEqual(done.returncode, 1)
        self.assertIn("131072", done.stdout)

    def test_unknown_family_and_missing_reports_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self._run(tmp, "llama").returncode, 1)
            done = self._run(tmp, "qwen4")
        self.assertEqual(done.returncode, 1)
        self.assertIn("missing", done.stdout)


if __name__ == "__main__":
    unittest.main()
