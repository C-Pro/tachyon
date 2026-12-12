"""Self-tests for tools/bench-guard.sh, the shared bench preflight.

Run: python3 -m unittest discover -s harness/soak/tests -p 'test_*.py' -v
"""

from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GUARD = ROOT / "tools" / "bench-guard.sh"


def _guard(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["bash", str(GUARD), *args],
                          capture_output=True, text=True, cwd=str(ROOT))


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

    def test_sample_shape(self):
        proc = _guard("sample", "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        sample = _record(proc)
        for key in ("swapouts", "page_size", "gpu_util", "free_mb"):
            self.assertIn(key, sample)
        self.assertIsInstance(sample["swapouts"], int)
        self.assertGreater(sample["page_size"], 0)


if __name__ == "__main__":
    unittest.main()
