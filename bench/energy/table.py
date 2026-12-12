#!/usr/bin/env python3
"""Turn energy_bench.py reports into the energy rows of docs/BENCHMARKS.md.

    python3 bench/energy/table.py REPORT.json [REPORT.json ...]            # print
    python3 bench/energy/table.py --update docs/BENCHMARKS.md REPORT.json  # rewrite
    python3 bench/energy/table.py --check docs/BENCHMARKS.md REPORT.json   # compare

Only a report that may be published becomes a row; anything else is refused
with the reason and exit code 3, and the page is left alone:

- `validation.valid` and `validation.complete` are true (quiet host, no swap,
  nominal thermal state, no CPU speed limit, not interrupted, no busy host);
- the decode energy is measured (`j_per_token` is not null), with at least 5
  valid repetitions in energy mode or a measured phase of at least 600 s in
  sustained mode (CONTRIBUTING.md, "Performance claims");
- when the run had a prefill phase, its J per prompt token is measured too;
- the MLX version and the quant are recorded.

A row carries the machine, the MLX version, the quant, the numbers and the
command (`--out`, `--base-url` and the interpreter path dropped); it carries no
host name, path or date. The page text between the two markers is the only
thing `--update` touches.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

BEGIN = "<!-- energy-table:begin -->"
END = "<!-- energy-table:end -->"
MIN_REPS = 5
MIN_SUSTAINED_S = 600.0
SCHEMA = "tachyon-energy/1"
DROP_WITH_VALUE = ("--out", "--base-url", "--api-key")

COLUMNS = (
    "Series", "Mode", "Chip", "RAM", "MLX", "Quant", "Decode tok/s",
    "Decode J/token", "Prefill J/1k prompt tokens", "Retention", "Settle",
)


class Refused(Exception):
    pass


def _num(value, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def refusals(report: dict) -> list[str]:
    """Why this report may not be published; empty when it may."""
    why: list[str] = []
    if report.get("schema") != SCHEMA:
        return [f"schema is {report.get('schema')!r}, not {SCHEMA}"]
    validation = report.get("validation") or {}
    summary = report.get("summary") or {}
    env = report.get("env") or {}
    workload = report.get("workload") or {}
    if not validation.get("valid"):
        why += [f"invalid run: {r}" for r in validation.get("invalid_reasons") or ["no reason recorded"]]
    if not validation.get("complete"):
        why.append("the run did not complete")
    if validation.get("host") is None:
        why.append("the busy-host checks did not run")
    if summary.get("j_per_token") is None:
        why.append("no decode energy was measured")
    if report.get("mode") == "energy" and (summary.get("valid_reps") or 0) < MIN_REPS:
        why.append(f"{summary.get('valid_reps') or 0} valid repetitions, need {MIN_REPS}")
    if report.get("mode") == "sustained" and (summary.get("duration_s") or 0) < MIN_SUSTAINED_S:
        why.append(f"measured phase of {summary.get('duration_s') or 0:.0f} s, need {MIN_SUSTAINED_S:.0f}")
    if (workload.get("prefill_tokens") or 0) > 0 and not (summary.get("prefill") or {}).get("valid"):
        why.append("no prefill energy was measured")
    if not env.get("mlx_version"):
        why.append("MLX version is not recorded")
    if not env.get("quant") or env.get("quant") == "unknown":
        why.append("--quant was not given")
    return why


def command_of(report: dict) -> str:
    argv = list((report.get("command") or {}).get("argv") or [])
    out = ["python3", "bench/energy/energy_bench.py"]
    skip = False
    for arg in argv[1:]:
        if skip:
            skip = False
        elif arg in DROP_WITH_VALUE:
            skip = True
        elif any(arg.startswith(flag + "=") for flag in DROP_WITH_VALUE):
            continue
        else:
            out.append(arg)
    return " ".join(out)


def row_of(report: dict, label: str) -> dict:
    summary = report["summary"]
    env = report["env"]
    prefill = summary.get("prefill") or {}
    spread = ""
    if report["mode"] == "energy" and summary.get("j_per_token_min") is not None:
        spread = f" ({summary['j_per_token_min']:.3f} to {summary['j_per_token_max']:.3f})"
    return {
        "Series": label,
        "Mode": report["mode"],
        "Chip": env.get("chip") or "unknown",
        "RAM": f"{env['ram_gib']:g} GiB" if env.get("ram_gib") else "-",
        "MLX": env["mlx_version"],
        "Quant": env["quant"],
        "Decode tok/s": _num(summary.get("decode_tok_s"), 1),
        "Decode J/token": _num(summary.get("j_per_token"), 3) + spread,
        "Prefill J/1k prompt tokens": _num(prefill.get("j_per_1k_prompt_tokens"), 1),
        "Retention": "-" if summary.get("retention_pct") is None else f"{summary['retention_pct']:.1f}%",
        "Settle": "-" if summary.get("settle_s") is None else f"{summary['settle_s']:.0f} s",
        "_command": command_of(report),
    }


def render(rows: list[dict]) -> str:
    if not rows:
        return "No measured rows yet."
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    for row in rows:
        lines.append("| " + " | ".join(str(row[c]).replace("|", "/") for c in COLUMNS) + " |")
    lines += ["", "Commands:", ""]
    for row in rows:
        lines.append(f"- `{row['Series']}`: `{row['_command']}`")
    return "\n".join(lines)


def load(paths: list[Path]) -> list[dict]:
    rows: list[dict] = []
    problems: list[str] = []
    for path in paths:
        try:
            report = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            problems.append(f"{path.name}: unreadable ({exc})")
            continue
        label = re.sub(r"[^A-Za-z0-9_.-]", "_", path.name.removesuffix("-energy.json").removesuffix(".json"))
        why = refusals(report)
        if why:
            problems += [f"{path.name}: {reason}" for reason in why]
        else:
            rows.append(row_of(report, label))
    if problems:
        raise Refused("\n".join(problems))
    rows.sort(key=lambda r: (r["Mode"], r["Series"]))
    return rows


def splice(page: str, body: str) -> str:
    if page.count(BEGIN) != 1 or page.count(END) != 1 or page.index(BEGIN) > page.index(END):
        raise Refused(f"the page needs exactly one {BEGIN} ... {END} pair")
    head, rest = page.split(BEGIN)
    _, tail = rest.split(END)
    return f"{head}{BEGIN}\n{body}\n{END}{tail}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reports", nargs="+", type=Path)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--update", type=Path, metavar="PAGE")
    mode.add_argument("--check", type=Path, metavar="PAGE")
    args = ap.parse_args(argv)
    try:
        body = render(load(args.reports))
        if args.update:
            args.update.write_text(splice(args.update.read_text(), body))
            print(f"table: wrote {len(args.reports)} report(s) to {args.update}")
        elif args.check:
            if splice(args.check.read_text(), body) != args.check.read_text():
                print(f"table: {args.check} differs from the reports", file=sys.stderr)
                return 1
            print("table: page matches the reports")
        else:
            print(body)
    except Refused as exc:
        print(f"table: refused, nothing written:\n{exc}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
