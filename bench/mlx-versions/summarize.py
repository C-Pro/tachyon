#!/usr/bin/env python3
"""Summarize a `bench/mlx-versions/run.sh` directory.

Reads the `METRIC` lines, the batched `timing` line and the profile tables the
existing bench binaries print; emits JSON and a Markdown table suitable for a
pull-request comment. No model runs here, so it is safe on any host.

Usage:
    summarize.py RUN_DIR [--out report.json] [--markdown report.md]
    summarize.py --selftest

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


def arm_rows(run_dir, workload, tag):
    pattern = os.path.join(run_dir, "logs", workload, f"{tag}-r*.log")
    files = sorted(glob.glob(pattern))
    if not files:
        fail(f"no logs for {workload}/{tag} (looked for {pattern})")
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
    if "exact_token_equal" in a_rows[0] or "exact_token_equal" in b_rows[0]:
        out["exactness"] = {
            "baseline": a_rows[0].get("exact_token_equal"),
            "candidate": b_rows[0].get("exact_token_equal"),
            "sessions": a_rows[0].get("exact_sessions"),
            "logits_hash_mismatch": {
                "baseline": a_rows[0].get("logits_hash_mismatch"),
                "candidate": b_rows[0].get("logits_hash_mismatch"),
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
    files = sorted(glob.glob(os.path.join(run_dir, "logs", profile, f"{tag}-*.log")))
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
                row[field] = stats(values)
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
            va = [ra[field]["median"]] if ra and field in ra else []
            vb = [rb[field]["median"]] if rb and field in rb else []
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
        },
        "workloads": {},
        "operations": {},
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
    for profile, key in PROFILES.items():
        report["operations"][key] = build_profile(run_dir, profile, tag_a, tag_b)
    return report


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
        f"- protocol: warmup {proto.get('warmup', '?')}, reps {proto.get('reps', '?')}, "
        f"cooldown {proto.get('cooldown_s', '?')} s, {proto.get('order', '?')}",
        "",
        "| workload | tokens/step | step A ms | step B ms | Δ step | tok/s A | tok/s B | Δ tok/s | tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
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
            f"| {workload} | {row['tokens_per_step']} | {sa} | {sb} | {sp} | {ta} | {tb} | {tp} | {tokens} |"
        )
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
            "| op | build A | build B | Δ build | encode A | encode B | Δ encode | wait A | wait B | Δ wait | total A | total B | Δ total |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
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
            lines.append(f"| {row['name']} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += [
        "decision: **screening only** — a cross-MLX-version series is not a gate "
        "(token hashes differ across MLX releases). Read the step delta for direction; the within-arm "
        "token hash is the correctness tripwire.",
    ]
    return "\n".join(lines) + "\n"


def selftest():
    with tempfile.TemporaryDirectory() as run_dir:
        meta = {
            "schema": "tachyon.mlx-versions/run/1",
            "baseline": {"label": "a", "mlx_version": "1"},
            "candidate": {"label": "b", "mlx_version": "2"},
            "host": {"model": "test", "os": "test", "arch": "arm64"},
            "checkpoint": {"index_sha256": "test"},
            "protocol": {"warmup": 1, "reps": 1, "cooldown_s": 0, "order": "AB"},
        }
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
            write(log("decode-b1", f"{arm}-r1.log"), speed[arm])
            write(log("decode-b8", f"{arm}-r1.log"), batch[arm])
            write(log("prefill-2k", f"{arm}-r1.log"), prefill[arm])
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
            write(log("op-step", f"{arm}-1.log"), step[arm])
            write(log("op-components", f"{arm}-1.log"), comps[arm])
            write(log("op-prefill", f"{arm}-1.log"), stage[arm])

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
        print("selftest ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--markdown")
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
    md = markdown(report)
    if args.markdown:
        with open(args.markdown, "w") as f:
            f.write(md)
    sys.stdout.write(md)


if __name__ == "__main__":
    main()
