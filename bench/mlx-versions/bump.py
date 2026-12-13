#!/usr/bin/env python3
"""A pull request that changes the pinned MLX version carries its version report.

Issue #47: bumping MLX runs the fixed step set on both versions and the pull
request reports the per-step delta and the per-operation host time. CI cannot
run the measurement (the hosted macOS runners have no Metal GPU and no model),
so it enforces the part it can: the pin, everywhere it is written, and the
committed report of the run that a person ran on a real machine.

    bump.py check --base BASE_SHA        # CI: compares the working tree with BASE_SHA
    bump.py pins                         # print the pin of every file

`check` fails when

- two files pin different MLX versions (all of PIN_FILES must agree), or
- the pin differs from BASE_SHA's and `bench/mlx-versions/reports/mlx-<old>-to-<new>/`
  has no `attest.json` and `report.md` that `validate_attest` accepts: the
  versions in the file match the bump, the two arms loaded different
  `libmlx` (distinct digests), the protocol has at least 5 repetitions, every
  fixed step (decode batch 1 and 8, 2k prefill) and every per-operation table
  has at least 5 samples per arm, and no within-arm tripwire fired.

`summarize.py RUN_DIR --attest DIR` writes that directory from a
`run.sh` run. The check proves the report exists and is complete and
consistent with the bump; it cannot prove the run happened (a reviewer reads the
deltas), and the deltas do not gate the merge: a cross-version series is
screening (docs/BENCH.md).

The script uses only the standard library and reads BASE_SHA through
`git show`, so the workflow passes the SHA in an environment variable and
never interpolates pull request text into a shell line.
"""

import argparse
import json
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORTS = "bench/mlx-versions/reports"

# `MLX_VERSION: "x"` in workflow env blocks and `mlx==x` in install commands.
PIN_FILES = (
    ".github/workflows/ci.yml",
    ".github/workflows/release.yml",
    ".github/workflows/fuzz.yml",
    "README.md",
    "CONTRIBUTING.md",
    "AGENTS.md",
    "rust/README.md",
)
CANONICAL = ".github/workflows/ci.yml"
PIN_RE = re.compile(r"(?:MLX_VERSION:\s*[\"']?|\bmlx==)(\d+(?:\.\d+)+[0-9A-Za-z.+-]*)")
MIN_SAMPLES = 5
STEPS = ("decode-b1", "decode-b8", "prefill-2k")
OPERATIONS = ("decode-step", "decode-components", "prefill-2048")


def pins_in(text):
    return sorted(set(PIN_RE.findall(text or "")))


def read_pins(read):
    """{path: [versions]} for every PIN_FILES entry `read(path)` returns text for."""
    out = {}
    for path in PIN_FILES:
        text = read(path)
        if text is not None:
            found = pins_in(text)
            if found:
                out[path] = found
    return out


def agreed_version(pins):
    """The one pinned version, or (None, problems) when files disagree."""
    versions = {v for found in pins.values() for v in found}
    problems = []
    if CANONICAL not in pins:
        problems.append(f"{CANONICAL} has no MLX_VERSION pin")
    if len(versions) > 1:
        detail = "; ".join(f"{p}: {', '.join(v)}" for p, v in sorted(pins.items()))
        problems.append(f"the pinned MLX versions disagree ({detail})")
    if problems:
        return None, problems
    return versions.pop(), []


def report_dir(old, new):
    return f"{REPORTS}/mlx-{old}-to-{new}"


def _n(entry, arm):
    return ((entry or {}).get(arm) or {}).get("n") or 0


def _digests(libmlx):
    return {label: set((arm or {}).get("sha256") or []) for label, arm in (libmlx or {}).items()}


def validate_attest(attest, old, new):
    """Problems that make `attest` unusable as the report of a bump `old` -> `new`."""
    problems = []
    if not isinstance(attest, dict):
        return ["attest.json is not a JSON object"]
    if attest.get("schema") != "tachyon.mlx-versions/attest/1":
        problems.append(f"schema is {attest.get('schema')!r}, expected tachyon.mlx-versions/attest/1")
    if (attest.get("baseline") or {}).get("mlx_version") != old:
        problems.append(f"baseline MLX is {(attest.get('baseline') or {}).get('mlx_version')!r}, "
                        f"the bump starts from {old}")
    if (attest.get("candidate") or {}).get("mlx_version") != new:
        problems.append(f"candidate MLX is {(attest.get('candidate') or {}).get('mlx_version')!r}, "
                        f"the bump goes to {new}")
    digests = _digests(attest.get("libmlx"))
    if len(digests) != 2 or any(not d for d in digests.values()):
        problems.append("libmlx digests of both arms are missing: the run did not prove the arms "
                        "load different libraries")
    else:
        a, b = digests.values()
        if a & b:
            problems.append("both arms resolved the same libmlx (identical sha256)")
    proto = attest.get("protocol") or {}
    for key in ("reps", "profile_runs"):
        if not isinstance(proto.get(key), int) or proto[key] < MIN_SAMPLES:
            problems.append(f"protocol.{key} is {proto.get(key)!r}, below {MIN_SAMPLES} "
                            "(CONTRIBUTING.md, Performance claims)")
    if not attest.get("host", {}).get("model"):
        problems.append("host.model is missing: a report names the machine")
    workloads = attest.get("workloads") or {}
    for step in STEPS:
        entry = (workloads.get(step) or {}).get("step_ms")
        if not entry or entry.get("delta_pct") is None:
            problems.append(f"no per-step delta for {step}")
            continue
        for arm in ("baseline", "candidate"):
            if _n(entry, arm) < MIN_SAMPLES:
                problems.append(f"{step}: {_n(entry, arm)} {arm} sample(s), need {MIN_SAMPLES}")
    operations = attest.get("operations") or {}
    for op in OPERATIONS:
        rows = (operations.get(op) or {}).get("rows") or []
        usable = [r for r in rows if _n(r.get("total"), "baseline") >= MIN_SAMPLES
                  and _n(r.get("total"), "candidate") >= MIN_SAMPLES]
        if not usable:
            problems.append(f"no per-operation host time with {MIN_SAMPLES}+ samples per arm "
                            f"for {op}")
    if attest.get("tripwires"):
        problems.append("a within-arm check failed in the run: " + "; ".join(attest["tripwires"]))
    return problems


def check(base_read, head_read, head_exists):
    """Returns (summary line, problems). The readers take a repo-relative path."""
    head_pins = read_pins(head_read)
    new, problems = agreed_version(head_pins)
    if problems:
        return "MLX pins are inconsistent", problems
    # The bump is the canonical pin's change; the other files must follow it
    # (checked above), whatever state they were in at the base.
    base_found = pins_in(base_read(CANONICAL))
    if len(base_found) != 1:
        return "MLX pin unreadable at the base", [
            f"{CANONICAL} at the base commit has {len(base_found)} MLX_VERSION pins; "
            "cannot tell whether this change bumps MLX"]
    old = base_found[0]
    if old == new:
        return f"MLX pin unchanged at {new}", []
    directory = report_dir(old, new)
    problems = []
    for name in ("attest.json", "report.md"):
        if not head_exists(f"{directory}/{name}"):
            problems.append(f"{directory}/{name} is missing: a pull request that bumps MLX "
                            f"{old} -> {new} carries the report of bench/mlx-versions/run.sh "
                            "(see docs/BENCH.md, \"Bumping MLX\")")
    if not problems:
        try:
            attest = json.loads(head_read(f"{directory}/attest.json"))
        except ValueError as e:
            return "MLX bump report unreadable", [f"{directory}/attest.json is not JSON: {e}"]
        problems += [f"{directory}/attest.json: {p}" for p in validate_attest(attest, old, new)]
        report = head_read(f"{directory}/report.md") or ""
        if old not in report or new not in report:
            problems.append(f"{directory}/report.md does not mention both versions")
    return f"MLX bump {old} -> {new}", problems


def git_show(repo, sha):
    def read(path):
        proc = subprocess.run(["git", "-C", repo, "show", f"{sha}:{path}"],
                              capture_output=True, text=True)
        return proc.stdout if proc.returncode == 0 else None
    return read


def fs_reader(repo):
    def read(path):
        try:
            with open(os.path.join(repo, path), encoding="utf-8") as f:
                return f.read()
        except OSError:
            return None
    return read


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="compare the working tree with a base commit")
    c.add_argument("--base", required=True, help="commit to compare against")
    c.add_argument("--repo", default=REPO)
    p = sub.add_parser("pins", help="print the MLX pin of every file")
    p.add_argument("--repo", default=REPO)
    args = ap.parse_args(argv)
    head = fs_reader(args.repo)
    if args.cmd == "pins":
        for path, found in read_pins(head).items():
            print(f"{path}: {', '.join(found)}")
        return 0
    if not re.fullmatch(r"[0-9a-fA-F]{7,64}", args.base):
        ap.error("--base must be a commit hash")
    summary, problems = check(git_show(args.repo, args.base), head,
                              lambda p: os.path.isfile(os.path.join(args.repo, p)))
    print(summary)
    for p in problems:
        line = p.replace("\n", " ").replace("\r", " ")
        print(f"::error::{line}" if os.environ.get("GITHUB_ACTIONS") else f"FAIL {line}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
