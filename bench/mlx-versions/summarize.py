#!/usr/bin/env python3
"""Summarize a `bench/mlx-versions/run.sh` directory.

Reads the `METRIC` lines, the batched `timing` line and the profile tables the
existing bench binaries print; emits JSON and a Markdown table suitable for a
pull-request comment. No model runs here, so it is safe on any host.

Usage:
    summarize.py RUN_DIR [--out report.json] [--markdown report.md] [--attest DIR]
    summarize.py --selftest

`--attest DIR` writes DIR/mlx-<old>-to-<new>/{attest.json,report.md}: the
public-safe part of the report (versions, libmlx digests, protocol, step and
per-operation deltas, no paths or host names). A pull request that changes the
pinned MLX version commits that directory under bench/mlx-versions/reports/;
bench/mlx-versions/bump.py checks it in CI.

A cross-MLX-version series is a screening observation, never a gate:
docs/BENCH.md: a cross-version run cannot keep the same token hash that a speed
claim needs, so it is screening, never a gate.
"""

import argparse
import glob
import json
import os
import re
import statistics
import sys
import tempfile
from typing import NoReturn

WORKLOADS = ("decode-b1", "decode-b8", "prefill-2k")
PROFILES = {
    "op-step": "decode-step",
    "op-components": "decode-components",
    "op-prefill": "prefill-2048",
}

METRIC_RE = re.compile(r"^METRIC ([A-Za-z0-9_]+)=(.*)$")
BATCH_RE = re.compile(
    r"^timing B=(\d+) serial_tok_s=([\d.]+) batch_tok_s=([\d.]+) speedup=([\d.]+)"
)
EXACT_RE = re.compile(
    r"^exact sessions=(\d+) token_equal=(\d+)/(\d+) logits_hash_mismatch=(\d+)/(\d+)"
)
ROW_RE = re.compile(
    r"^(?P<name>.+?)\s+build\s+(?P<build>-?[\d.]+)\s+encode\s+(?P<encode>-?[\d.]+)"
    r"\s+wait\s+(?P<wait>-?[\d.]+)\s+total\s+(?P<total>-?[\d.]+) ms$"
)
STAGE_RE = re.compile(r"^(?P<name>.+?)\s+(?P<total>-?[\d.]+) ms$")


def fail(msg) -> NoReturn:
    raise SystemExit(f"summarize: {msg}")


def med(values):
    return statistics.median(values)


def stats(values):
    if not values:
        return None
    return {
        "n": len(values),
        "median": med(values),
        "min": min(values),
        "max": max(values),
    }


def compare(a_values, b_values):
    if not a_values or not b_values:
        return None
    a, b = stats(a_values), stats(b_values)
    delta = b["median"] - a["median"]
    return {
        "baseline": a,
        "candidate": b,
        "delta": delta,
        "delta_pct": 100.0 * delta / a["median"] if a["median"] else None,
    }


def metrics(text):
    out = {}
    for line in text.splitlines():
        m = METRIC_RE.match(line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def number(d, key, where):
    if key not in d:
        fail(f"{where}: METRIC {key} missing")
    try:
        return float(d[key])
    except ValueError:
        fail(f"{where}: METRIC {key} is not a number: {d[key]!r}")


def workload_row(workload, text, where):
    if workload == "decode-b8":
        batch = None
        for line in text.splitlines():
            m = BATCH_RE.match(line)
            if m:
                batch = {
                    "batch": int(m.group(1)),
                    "serial_tok_s": float(m.group(2)),
                    "batch_tok_s": float(m.group(3)),
                    "speedup": float(m.group(4)),
                }
        if batch is None:
            fail(f"{where}: timing B= line missing")
        row = {
            "step_ms": 1000.0 * batch["batch"] / batch["batch_tok_s"],
            "tok_s": batch["batch_tok_s"],
            "tokens_per_step": batch["batch"],
            "serial_tok_s": batch["serial_tok_s"],
            "speedup": batch["speedup"],
        }
        for line in text.splitlines():
            e = EXACT_RE.match(line)
            if e:
                row["exact_token_equal"] = int(e.group(2))
                row["exact_sessions"] = int(e.group(1))
                row["logits_hash_mismatch"] = int(e.group(4))
        return row

    m = metrics(text)
    if workload == "decode-b1":
        return {
            "step_ms": number(m, "decode_ms_per_tok", where),
            "tok_s": number(m, "decode_tok_s", where),
            "tokens_per_step": 1,
            "ttft_ms": number(m, "ttft_ms", where),
            "itl_p50_ms": number(m, "itl_p50_ms", where),
            "token_hash": m.get("token_hash"),
        }
    if workload == "prefill-2k":
        tokens = number(m, "prompt_tokens", where)
        step = number(m, "prefill_ms", where)
        return {
            "step_ms": step,
            "tok_s": number(m, "prefill_tok_s", where),
            "tokens_per_step": int(tokens),
            "ms_per_token": step / tokens,
            "token_hash": m.get("token_hash"),
        }
    fail(f"unknown workload {workload}")


def arm_logs(directory, tag, kind):
    """Logs named `<tag>-<kind><number>.log`, matched exactly.

    A glob like `<tag>-r*` also picks up another arm whose label starts with
    this one (`main` and `main-fix`), and warmup logs are never `-r<number>`.
    """
    pattern = re.compile(re.escape(tag) + "-" + kind + r"(\d+)\.log$")
    found = []
    for path in glob.glob(os.path.join(directory, "*.log")):
        m = pattern.fullmatch(os.path.basename(path))
        if m:
            found.append((int(m.group(1)), path))
    return [path for _, path in sorted(found)]


def arm_rows(run_dir, workload, tag):
    directory = os.path.join(run_dir, "logs", workload)
    files = arm_logs(directory, tag, "r")
    if not files:
        fail(f"no logs for {workload}/{tag} (looked for {tag}-r<N>.log in {directory})")
    rows = []
    for path in files:
        with open(path) as f:
            rows.append(workload_row(workload, f.read(), path))
    return rows


def token_hash_values(rows):
    return sorted({r["token_hash"] for r in rows if r.get("token_hash")})


def build_workload(workload, a_rows, b_rows):
    out = {
        "tokens_per_step": a_rows[0]["tokens_per_step"],
        "reps": {"baseline": len(a_rows), "candidate": len(b_rows)},
    }
    for key in ("step_ms", "tok_s", "ms_per_token"):
        a = [r[key] for r in a_rows if key in r]
        b = [r[key] for r in b_rows if key in r]
        if a or b:
            out[key] = compare(a, b)
    for key in ("ttft_ms", "itl_p50_ms", "serial_tok_s", "speedup"):
        a = [r[key] for r in a_rows if key in r]
        b = [r[key] for r in b_rows if key in r]
        if a or b:
            out[key] = compare(a, b)
    if any("exact_token_equal" in r for r in a_rows + b_rows):
        # Worst rep per arm: one bad rep is a failure, not a median.
        def worst(rows, key, pick):
            vals = [r[key] for r in rows if key in r]
            return pick(vals) if vals else None

        out["exactness"] = {
            "baseline": worst(a_rows, "exact_token_equal", min),
            "candidate": worst(b_rows, "exact_token_equal", min),
            "sessions": worst(a_rows + b_rows, "exact_sessions", min),
            "logits_hash_mismatch": {
                "baseline": worst(a_rows, "logits_hash_mismatch", max),
                "candidate": worst(b_rows, "logits_hash_mismatch", max),
            },
        }
    ha, hb = token_hash_values(a_rows), token_hash_values(b_rows)
    if ha or hb:
        out["token_hash"] = {
            "baseline": ha,
            "candidate": hb,
            "stable_within_baseline": len(ha) == 1,
            "stable_within_candidate": len(hb) == 1,
            "same": ha == hb,
        }
    return out


def tripwires(workloads):
    """Within-arm correctness failures: unstable hashes, unequal batch tokens."""
    out = []
    for name, row in workloads.items():
        th = row.get("token_hash")
        if th:
            for arm in ("baseline", "candidate"):
                if not th[f"stable_within_{arm}"]:
                    hashes = th[arm]
                    out.append(f"{name}: {arm} token hash not stable across reps "
                               f"({len(hashes)} distinct: {', '.join(hashes) or 'none'})")
        ex = row.get("exactness")
        if ex:
            for arm in ("baseline", "candidate"):
                if ex[arm] is None or ex[arm] != ex["sessions"]:
                    out.append(f"{name}: {arm} batched tokens equal serial in "
                               f"{ex[arm]}/{ex['sessions']} sessions")
    return out


def parse_profile(text):
    rows = {}
    for line in text.splitlines():
        m = ROW_RE.match(line.strip())
        if m:
            rows[m.group("name")] = {
                "build": float(m.group("build")),
                "encode": float(m.group("encode")),
                "wait": float(m.group("wait")),
                "total": float(m.group("total")),
            }
            continue
        m = STAGE_RE.match(line.strip())
        if m:
            rows[m.group("name")] = {
                "build": None,
                "encode": None,
                "wait": None,
                "total": float(m.group("total")),
            }
    return rows


def profile_rows(run_dir, profile, tag):
    files = arm_logs(os.path.join(run_dir, "logs", profile), tag, "")
    if not files:
        fail(f"no {profile} logs for {tag}")
    per_log = []
    for path in files:
        with open(path) as f:
            parsed = parse_profile(f.read())
        if not parsed:
            fail(f"{path}: no profile rows")
        per_log.append(parsed)
    names = []
    for parsed in per_log:
        for name in parsed:
            if name not in names:
                names.append(name)
    out = []
    for name in names:
        row = {"name": name}
        for field in ("build", "encode", "wait", "total"):
            values = [
                parsed[name][field]
                for parsed in per_log
                if name in parsed and parsed[name][field] is not None
            ]
            if values:
                row[field] = dict(stats(values), values=values)
        out.append(row)
    return out


def build_profile(run_dir, profile, tag_a, tag_b):
    a = profile_rows(run_dir, profile, tag_a)
    b = profile_rows(run_dir, profile, tag_b)
    by_name = {row["name"]: row for row in b}
    names = [row["name"] for row in a] + [n for n in by_name if n not in {r["name"] for r in a}]
    rows = []
    a_by_name = {row["name"]: row for row in a}
    for name in names:
        ra, rb = a_by_name.get(name), by_name.get(name)
        row = {"name": name}
        for field in ("build", "encode", "wait", "total"):
            # Every run, not a median of them: the table shows n and spread.
            va = ra[field]["values"] if ra and field in ra else []
            vb = rb[field]["values"] if rb and field in rb else []
            row[field] = compare(va, vb)
        rows.append(row)
    return {"rows": rows}


def load_meta(run_dir):
    path = os.path.join(run_dir, "meta.json")
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return json.load(f)


def build_report(run_dir, tag_a=None, tag_b=None):
    meta = load_meta(run_dir)
    tag_a = tag_a or meta.get("baseline", {}).get("label")
    tag_b = tag_b or meta.get("candidate", {}).get("label")
    if not tag_a or not tag_b:
        fail("arm labels missing: pass --baseline/--candidate or write meta.json")
    report = {
        "schema": "tachyon.mlx-versions/1",
        "gate": False,
        "baseline": meta.get("baseline", {"label": tag_a}),
        "candidate": meta.get("candidate", {"label": tag_b}),
        "environment": {
            "host": meta.get("host"),
            "rustc": meta.get("rustc"),
            "checkpoint": meta.get("checkpoint"),
            "protocol": meta.get("protocol"),
            "workloads": meta.get("workloads"),
            "libmlx": meta.get("libmlx"),
            "dyld_unset": meta.get("dyld_unset"),
        },
        "workloads": {},
        "operations": {},
        "tripwires": [],
        "notes": [
            "cross-version comparison is screening, not a gate (token hashes differ)",
            "per-step times come from each arm's own binary; the model and prompt"
            " ids are identical, the linked MLX differs by design",
        ],
    }
    for workload in WORKLOADS:
        report["workloads"][workload] = build_workload(
            workload,
            arm_rows(run_dir, workload, tag_a),
            arm_rows(run_dir, workload, tag_b),
        )
    report["tripwires"] = tripwires(report["workloads"])
    for profile, key in PROFILES.items():
        report["operations"][key] = build_profile(run_dir, profile, tag_a, tag_b)
    return report


ATTEST_SCHEMA = "tachyon.mlx-versions/attest/1"
VERSION_RE = re.compile(r"^[0-9][0-9A-Za-z.+-]*$")


def build_attest(report):
    """The committed, public-safe record of a run: no paths, host names or dates."""
    env = report["environment"]
    host = env.get("host") or {}
    ckpt = env.get("checkpoint") or {}
    proto = env.get("protocol") or {}
    libmlx = {label: {"sha256": sorted(arm.get("sha256", []))}
              for label, arm in (env.get("libmlx") or {}).items()}
    return {
        "schema": ATTEST_SCHEMA,
        "gate": False,
        "command": "bench/mlx-versions/run.sh",
        "baseline": {k: report["baseline"].get(k) for k in ("label", "mlx_version", "revision")},
        "candidate": {k: report["candidate"].get(k) for k in ("label", "mlx_version", "revision")},
        "host": {k: host.get(k) for k in ("model", "os", "arch")},
        "checkpoint_index_sha256": ckpt.get("index_sha256"),
        "protocol": proto,
        "workloads_config": env.get("workloads"),
        "libmlx": libmlx,
        "workloads": {
            name: {k: row.get(k) for k in ("tokens_per_step", "reps", "step_ms", "tok_s",
                                           "exactness", "token_hash")
                   if row.get(k) is not None}
            for name, row in report["workloads"].items()},
        "operations": report["operations"],
        "tripwires": report["tripwires"],
    }


def write_attest(report, directory):
    """Write DIR/mlx-<old>-to-<new>/{attest.json,report.md}; returns the directory."""
    old = report["baseline"].get("mlx_version")
    new = report["candidate"].get("mlx_version")
    for v in (old, new):
        if not isinstance(v, str) or not VERSION_RE.match(v):
            fail(f"cannot name the report: MLX version {v!r} is missing or odd "
                 "(is meta.json from run.sh in the run directory?)")
    out = os.path.join(directory, f"mlx-{old}-to-{new}")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "attest.json"), "w") as f:
        json.dump(build_attest(report), f, indent=1, sort_keys=True)
        f.write("\n")
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write(markdown(report))
    return out


def fmt(value, digits=2):
    if value is None:
        return "-"
    return f"{value:.{digits}f}"


def pct(entry):
    if not entry or entry["delta_pct"] is None:
        return "-"
    return f"{entry['delta_pct']:+.1f}%"


def md_cell(entry, digits=2):
    if not entry:
        return ("-", "-", "-")
    return (
        fmt(entry["baseline"]["median"], digits),
        fmt(entry["candidate"]["median"], digits),
        pct(entry),
    )


def libmlx_line(libmlx):
    if not libmlx:
        return "- libmlx: not recorded (no libmlx.json in the run); the arms are not proven to differ"
    parts = []
    for label, arm in libmlx.items():
        digests = ", ".join(d[:12] for d in arm.get("sha256", [])) or "?"
        parts.append(f"`{label}` sha256 `{digests}`")
    return "- libmlx loaded (resolved through each binary's rpath, DYLD_* unset): " + "; ".join(parts)


def within_arm(row):
    """Per-arm correctness cell: hash stability, or batched-vs-serial equality."""
    ex = row.get("exactness")
    if ex:
        return f"exact A {ex['baseline']}/{ex['sessions']}, B {ex['candidate']}/{ex['sessions']}"
    th = row.get("token_hash")
    if not th:
        return "-"
    cells = []
    for arm, letter in (("baseline", "A"), ("candidate", "B")):
        n = len(th[arm])
        cells.append(f"{letter} stable" if th[f"stable_within_{arm}"] else f"{letter} UNSTABLE ({n} hashes)")
    return ", ".join(cells)


def markdown(report):
    base, cand = report["baseline"], report["candidate"]
    env = report["environment"]
    host = env.get("host") or {}
    proto = env.get("protocol") or {}
    ckpt = env.get("checkpoint") or {}
    lines = [
        "## MLX version comparison (screening)",
        "",
        f"- baseline: `{base.get('label')}` (MLX {base.get('mlx_version', '?')})",
        f"- candidate: `{cand.get('label')}` (MLX {cand.get('mlx_version', '?')})",
        f"- host: {host.get('model', '?')} / {host.get('os', '?')} / {host.get('arch', '?')}",
        f"- checkpoint: index sha256 `{ckpt.get('index_sha256', '?')}`",
        libmlx_line(env.get("libmlx")),
        f"- protocol: warmup {proto.get('warmup', '?')}, reps {proto.get('reps', '?')}, "
        f"cooldown {proto.get('cooldown_s', '?')} s, {proto.get('order', '?')}",
        "",
        "| workload | tokens/step | step A ms | step B ms | Δ step | tok/s A | tok/s B | Δ tok/s | tokens A vs B | within each arm |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for workload, row in report["workloads"].items():
        step = row.get("step_ms") or {}
        tps = row.get("tok_s") or {}
        sa, sb, sp = md_cell(step, 3)
        ta, tb, tp = md_cell(tps)
        th = row.get("token_hash") or {}
        if th.get("same"):
            tokens = "same"
        elif th:
            tokens = "differ"
        else:
            tokens = "-"
        lines.append(
            f"| {workload} | {row['tokens_per_step']} | {sa} | {sb} | {sp} | {ta} | {tb} | {tp} | {tokens} | {within_arm(row)} |"
        )
    lines += ["", "### Within-arm checks", ""]
    if report.get("tripwires"):
        lines += [f"- FAIL {t}" for t in report["tripwires"]]
        lines.append("- the step deltas above are not trustworthy until these are explained")
    else:
        lines.append("- token hashes are stable across reps in each arm, and batched tokens "
                     "equal serial tokens in every rep")
    lines.append("")
    for workload, row in report["workloads"].items():
        step = row.get("step_ms")
        if step:
            lines.append(
                f"- {workload} step spread: A {fmt(step['baseline']['min'], 3)}..{fmt(step['baseline']['max'], 3)} ms, "
                f"B {fmt(step['candidate']['min'], 3)}..{fmt(step['candidate']['max'], 3)} ms"
            )
    lines += ["", "### Per-operation host time", ""]
    for key, table in report["operations"].items():
        lines += [
            f"**{key}**",
            "",
            "| op | build A | build B | Δ build | encode A | encode B | Δ encode | wait A | wait B | Δ wait | total A | total B | Δ total | n A/B | total A min..max | total B min..max |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        runs = 0
        for row in table["rows"]:
            cells = []
            for field in ("build", "encode", "wait", "total"):
                entry = row.get(field)
                if not entry:
                    cells.extend(["-", "-", "-"])
                else:
                    cells.extend(
                        [fmt(entry["baseline"]["median"], 3), fmt(entry["candidate"]["median"], 3), pct(entry)]
                    )
            tot = row.get("total")
            if tot:
                a, b = tot["baseline"], tot["candidate"]
                cells += [f"{a['n']}/{b['n']}",
                          f"{fmt(a['min'], 3)}..{fmt(a['max'], 3)}",
                          f"{fmt(b['min'], 3)}..{fmt(b['max'], 3)}"]
                runs = max(runs, min(a["n"], b["n"]))
            else:
                cells += ["-", "-", "-"]
            lines.append(f"| {row['name']} | " + " | ".join(cells) + " |")
        lines.append("")
        if runs < 5:
            lines += [f"Only {runs} run(s) per arm: below the 5 CONTRIBUTING.md asks for, "
                      "so the spread is indicative only.", ""]
    lines += [
        "decision: **screening only** — a cross-MLX-version series is not a gate "
        "(token hashes differ across MLX releases). Read the step delta for direction; the within-arm "
        "checks above are the correctness tripwire.",
    ]
    return "\n".join(lines) + "\n"


def write_fixture(run_dir, reps=1, libmlx=None, versions=("1", "2")):
    """A synthetic run directory with `reps` identical reps per arm (tests and selftest)."""
    meta = {
        "schema": "tachyon.mlx-versions/run/1",
        "baseline": {"label": "a", "mlx_version": versions[0]},
        "candidate": {"label": "b", "mlx_version": versions[1]},
        "host": {"model": "test", "os": "test", "arch": "arm64"},
        "checkpoint": {"index_sha256": "test"},
        "protocol": {"warmup": 1, "reps": reps, "cooldown_s": 0, "order": "AB",
                     "profile_runs": reps},
    }
    if libmlx:
        meta["libmlx"] = libmlx
    with open(os.path.join(run_dir, "meta.json"), "w") as f:
        json.dump(meta, f)

    def log(*parts):
        path = os.path.join(run_dir, "logs", *parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return path

    def write(path, text):
        with open(path, "w") as f:
            f.write(text)

    speed = {
        "a": "METRIC decode_tok_s=62.5000\nMETRIC decode_ms_per_tok=16.0000\n"
        "METRIC ttft_ms=150.0000\nMETRIC itl_p50_ms=16.0000\nMETRIC token_hash=111\n",
        "b": "METRIC decode_tok_s=66.6667\nMETRIC decode_ms_per_tok=15.0000\n"
        "METRIC ttft_ms=140.0000\nMETRIC itl_p50_ms=15.0000\nMETRIC token_hash=222\n",
    }
    prefill = {
        "a": "METRIC prefill_tok_s=5120.0000\nMETRIC prefill_ms=400.0000\n"
        "METRIC prompt_tokens=2048\nMETRIC token_hash=111\n",
        "b": "METRIC prefill_tok_s=5389.4737\nMETRIC prefill_ms=380.0000\n"
        "METRIC prompt_tokens=2048\nMETRIC token_hash=222\n",
    }
    batch = {
        "a": "exact sessions=8 token_equal=8/8 logits_hash_mismatch=0/448 first_bad=None\n"
        "timing B=8 serial_tok_s=40.00 batch_tok_s=80.00 speedup=2.000\n",
        "b": "exact sessions=8 token_equal=8/8 logits_hash_mismatch=0/448 first_bad=None\n"
        "timing B=8 serial_tok_s=44.00 batch_tok_s=88.00 speedup=2.000\n",
    }
    for arm in ("a", "b"):
        for i in range(1, reps + 1):
            write(log("decode-b1", f"{arm}-r{i}.log"), speed[arm])
            write(log("decode-b8", f"{arm}-r{i}.log"), batch[arm])
            write(log("prefill-2k", f"{arm}-r{i}.log"), prefill[arm])
    step = {
        "a": "FULL decode step                         build   0.100  encode   0.200  wait   1.700  total   2.000 ms\n",
        "b": "FULL decode step                         build   0.100  encode   0.200  wait   1.600  total   1.900 ms\n",
    }
    comps = {
        "a": "noop (1 add)                             build   0.010  encode   0.020  wait   0.030  total   0.060 ms\n",
        "b": "noop (1 add)                             build   0.010  encode   0.020  wait   0.027  total   0.057 ms\n",
    }
    stage = {
        "a": "O0 S2048 real chunk                             372.740 ms\nO0 S2048 gdn-layer moe                          133.964 ms\n",
        "b": "O0 S2048 real chunk                             360.000 ms\nO0 S2048 gdn-layer moe                          130.000 ms\n",
    }
    for arm in ("a", "b"):
        for i in range(1, reps + 1):
            write(log("op-step", f"{arm}-{i}.log"), step[arm])
            write(log("op-components", f"{arm}-{i}.log"), comps[arm])
            write(log("op-prefill", f"{arm}-{i}.log"), stage[arm])



def selftest():
    with tempfile.TemporaryDirectory() as run_dir:
        write_fixture(run_dir)
        report = build_report(run_dir)
        b1 = report["workloads"]["decode-b1"]
        assert abs(b1["step_ms"]["delta_pct"] - (-6.25)) < 1e-9, b1["step_ms"]
        assert abs(b1["tok_s"]["candidate"]["median"] - 66.6667) < 1e-6
        b8 = report["workloads"]["decode-b8"]
        assert abs(b8["step_ms"]["candidate"]["median"] - 90.9090909) < 1e-6, b8["step_ms"]
        pf = report["workloads"]["prefill-2k"]
        assert abs(pf["step_ms"]["delta_pct"] - (-5.0)) < 1e-9
        assert abs(pf["ms_per_token"]["candidate"]["median"] - 380.0 / 2048) < 1e-9
        assert report["workloads"]["decode-b1"]["token_hash"]["same"] is False
        assert abs(report["operations"]["decode-step"]["rows"][0]["total"]["delta_pct"] - (-5.0)) < 1e-9
        assert report["operations"]["prefill-2048"]["rows"][0]["build"] is None
        md = markdown(report)
        assert "decode-b1" in md and "Per-operation host time" in md
        assert "screening only" in md
        assert "| A stable, B stable |" in md and "exact A 8/8, B 8/8" in md, md
        assert "token hashes are stable across reps" in md
        assert "Only 1 run(s) per arm" in md
        assert "libmlx: not recorded" in md
    selftest_edges()
    print("selftest ok")


def selftest_edges():
    """Label prefixes, warmup logs, unstable hashes, failed exactness, op spread."""
    def speed(hash_, ms):
        return (f"METRIC decode_tok_s={1000 / ms:.4f}\nMETRIC decode_ms_per_tok={ms}\n"
                f"METRIC ttft_ms=100\nMETRIC itl_p50_ms={ms}\nMETRIC token_hash={hash_}\n")

    def prefill(ms):
        return (f"METRIC prefill_tok_s={2048000 / ms:.4f}\nMETRIC prefill_ms={ms}\n"
                "METRIC prompt_tokens=2048\nMETRIC token_hash=9\n")

    def batch(equal):
        return (f"exact sessions=8 token_equal={equal}/8 logits_hash_mismatch=0/448\n"
                "timing B=8 serial_tok_s=40.00 batch_tok_s=80.00 speedup=2.000\n")

    def op(total):
        return (f"FULL decode step    build 0.1  encode 0.2  wait {total - 0.3:.3f}  "
                f"total {total:.3f} ms\n")

    with tempfile.TemporaryDirectory() as run_dir:
        def write(rel, text):
            path = os.path.join(run_dir, "logs", rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(text)

        # `main` has an unstable hash and a failing batch rep; `main-fix` shares
        # its prefix and must not leak into it. r10 sorts after r2 numerically.
        write("decode-b1/main-r1.log", speed("1", 16.0))
        write("decode-b1/main-r2.log", speed("2", 16.0))
        write("decode-b1/main-r10.log", speed("1", 16.0))
        write("decode-b1/main-warmup.log", "no metrics here\n")
        write("decode-b1/main-fix-r1.log", speed("7", 1.0))
        write("decode-b1/main-fix-r2.log", speed("7", 1.0))
        for rep_ in (1, 2):
            write(f"decode-b8/main-r{rep_}.log", batch(8 if rep_ == 1 else 5))
            write(f"decode-b8/main-fix-r{rep_}.log", batch(8))
            write(f"prefill-2k/main-r{rep_}.log", prefill(400.0))
            write(f"prefill-2k/main-fix-r{rep_}.log", prefill(380.0))
        for n, total in enumerate((2.0, 2.2, 2.1), 1):
            write(f"op-step/main-{n}.log", op(total))
            write(f"op-components/main-{n}.log", op(total))
            write(f"op-prefill/main-{n}.log", "O0 S2048 real chunk   372.740 ms\n")
        for n, total in enumerate((1.9, 1.8, 1.7, 1.95), 1):
            write(f"op-step/main-fix-{n}.log", op(total))
            write(f"op-components/main-fix-{n}.log", op(total))
            write(f"op-prefill/main-fix-{n}.log", "O0 S2048 real chunk   360.000 ms\n")
        write("op-step/main-2-1.log", op(99.0))  # another arm's name: `main-2`

        report = build_report(run_dir, "main", "main-fix")
        b1 = report["workloads"]["decode-b1"]
        assert b1["reps"] == {"baseline": 3, "candidate": 2}, b1["reps"]
        assert b1["token_hash"]["stable_within_baseline"] is False
        assert b1["token_hash"]["stable_within_candidate"] is True
        assert report["workloads"]["decode-b8"]["exactness"]["baseline"] == 5
        fails = report["tripwires"]
        assert len(fails) == 2 and "baseline token hash not stable" in fails[0] and \
            "baseline batched tokens equal serial in 5/8" in fails[1], fails
        step = report["operations"]["decode-step"]["rows"][0]["total"]
        assert step["baseline"]["n"] == 3 and step["candidate"]["n"] == 4, step
        assert (step["baseline"]["min"], step["baseline"]["max"]) == (2.0, 2.2)
        assert (step["candidate"]["min"], step["candidate"]["max"]) == (1.7, 1.95)
        assert abs(step["baseline"]["median"] - 2.1) < 1e-9
        md = markdown(report)
        assert "A UNSTABLE (2 hashes), B stable" in md, md
        assert "FAIL decode-b1: baseline token hash not stable" in md
        assert "| 3/4 | 2.000..2.200 | 1.700..1.950 |" in md, md
        assert "Only 3 run(s) per arm" in md


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--markdown")
    ap.add_argument("--attest", metavar="DIR",
                    help="write DIR/mlx-<old>-to-<new>/{attest.json,report.md}")
    ap.add_argument("--baseline")
    ap.add_argument("--candidate")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.run_dir:
        ap.error("RUN_DIR is required unless --selftest")
    report = build_report(args.run_dir, args.baseline, args.candidate)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1, sort_keys=True)
            f.write("\n")
    if args.attest:
        print(f"attest: {write_attest(report, args.attest)}", file=sys.stderr)
    md = markdown(report)
    if args.markdown:
        with open(args.markdown, "w") as f:
            f.write(md)
    sys.stdout.write(md)


if __name__ == "__main__":
    main()
