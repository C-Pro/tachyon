"""Tests of the published-table renderer: refused reports and the page splice.

    python3 -m unittest discover -s bench/energy -p 'test_*.py'
"""

import contextlib
import copy
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import table

GOOD = {
    "schema": "tachyon-energy/1",
    "mode": "energy",
    "command": {"argv": ["/abs/path/bench/energy/energy_bench.py", "--out", "runs/x", "--label", "q",
                         "--api-key", "REDACTED", "--quant", "affine-4bit-g64", "--reps", "5"]},
    "env": {"chip": "Apple M5 Max", "ram_gib": 128.0, "mlx_version": "0.32.5", "quant": "affine-4bit-g64"},
    "workload": {"prefill_tokens": 4096},
    "summary": {
        "valid_reps": 5, "decode_tok_s": 71.234, "j_per_token": 0.4123,
        "j_per_token_min": 0.4001, "j_per_token_max": 0.4302,
        "prefill": {"valid": True, "j_per_1k_prompt_tokens": 12.34},
    },
    "validation": {"valid": True, "complete": True, "invalid_reasons": [], "host": {"busy": False}},
}

PAGE = "# T\n\n" + table.BEGIN + "\nNo measured rows yet.\n" + table.END + "\n\ntail\n"


class TableTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="table-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def write(self, name, report):
        path = self.tmp / name
        path.write_text(json.dumps(report))
        return path

    def edited(self, **path_values):
        report = copy.deepcopy(GOOD)
        for dotted, value in path_values.items():
            node = report
            *parents, leaf = dotted.split("__")
            for key in parents:
                node = node[key]
            node[leaf] = value
        return report

    def test_a_good_report_becomes_a_row_without_paths_or_secrets(self):
        rows = table.load([self.write("q-energy.json", GOOD)])
        text = table.render(rows)
        self.assertIn("| q | energy | Apple M5 Max | 128 GiB | 0.32.5 | affine-4bit-g64 | 71.2 |", text)
        self.assertIn("0.412 (0.400 to 0.430)", text)
        self.assertIn("12.3", text)
        self.assertIn("`q`: `python3 bench/energy/energy_bench.py --label q"
                      " --quant affine-4bit-g64 --reps 5`", text)
        self.assertNotIn("api-key", text)
        self.assertNotIn("/abs/path", text)
        self.assertNotIn("runs/x", text)

    def test_every_refusal(self):
        cases = {
            "invalid run": self.edited(validation__valid=False,
                                       validation__invalid_reasons=["thermal pressure reached moderate"]),
            "did not complete": self.edited(validation__complete=False),
            "busy-host checks did not run": self.edited(validation__host=None),
            "no decode energy": self.edited(summary__j_per_token=None),
            "3 valid repetitions": self.edited(summary__valid_reps=3),
            "no prefill energy": self.edited(summary__prefill={"valid": False}),
            "MLX version is not recorded": self.edited(env__mlx_version=None),
            "--quant was not given": self.edited(env__quant="unknown"),
            "schema": self.edited(schema="other/1"),
        }
        for needle, report in cases.items():
            with self.subTest(needle):
                with self.assertRaises(table.Refused) as ctx:
                    table.load([self.write("r.json", report)])
                self.assertIn(needle, str(ctx.exception))

    def test_a_short_sustained_run_is_refused(self):
        report = self.edited(mode="sustained", summary__duration_s=120.0)
        with self.assertRaises(table.Refused) as ctx:
            table.load([self.write("s.json", report)])
        self.assertIn("need 600", str(ctx.exception))

    def test_prefill_is_not_required_when_the_run_skipped_it(self):
        report = self.edited(workload__prefill_tokens=0, summary__prefill=None)
        rows = table.load([self.write("n.json", report)])
        self.assertEqual(rows[0]["Prefill J/1k prompt tokens"], "-")

    def test_one_bad_report_refuses_all(self):
        good = self.write("a.json", GOOD)
        bad = self.write("b.json", self.edited(summary__valid_reps=1))
        with self.assertRaises(table.Refused):
            table.load([good, bad])

    def test_unreadable_report(self):
        path = self.tmp / "x.json"
        path.write_text("{")
        with self.assertRaises(table.Refused):
            table.load([path])

    def test_update_rewrites_only_the_marked_block_and_check_agrees(self):
        page = self.tmp / "page.md"
        page.write_text(PAGE)
        report = self.write("q-energy.json", GOOD)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(table.main(["--update", str(page), str(report)]), 0)
            self.assertEqual(table.main(["--check", str(page), str(report)]), 0)
        text = page.read_text()
        self.assertTrue(text.startswith("# T\n\n" + table.BEGIN))
        self.assertTrue(text.endswith(table.END + "\n\ntail\n"))
        self.assertIn("| q |", text)
        self.assertNotIn("No measured rows yet", text)

    def test_check_fails_on_a_stale_page(self):
        page = self.tmp / "page.md"
        page.write_text(PAGE)
        report = self.write("q-energy.json", GOOD)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(table.main(["--check", str(page), str(report)]), 1)

    def test_a_refused_report_leaves_the_page_alone(self):
        page = self.tmp / "page.md"
        page.write_text(PAGE)
        bad = self.write("b.json", self.edited(validation__complete=False))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(table.main(["--update", str(page), str(bad)]), 3)
        self.assertEqual(page.read_text(), PAGE)

    def test_a_page_without_markers_is_refused(self):
        with self.assertRaises(table.Refused):
            table.splice("# no markers\n", "x")

    def test_the_shipped_page_has_the_markers(self):
        page = Path(__file__).resolve().parents[2] / "docs" / "BENCHMARKS.md"
        table.splice(page.read_text(), "x")  # raises Refused without exactly one marker pair


if __name__ == "__main__":
    unittest.main()
