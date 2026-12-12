#!/usr/bin/env python3
"""Concurrency sweep across several engines, interleaved in rotated order.

Engines cannot share a process and two copies of a large model do not fit in
memory together, so the arms of a comparison run one at a time. For every
round this driver starts one engine from its launch command, waits until it
answers, runs one `http_bench.py --arms sweep` pass (c = 1, 2, 4, 8 by
default, one warmup pass and one measured pass per level), stops the engine
and moves to the next. The order of the arms rotates from round to round
(A B, B A, ...), so thermal drift and background load hit every arm in every
position equally; the number of rounds is the repetition count of
CONTRIBUTING.md "Performance claims" (median and spread over at least 5, so
at least 6 here: the count is even).

All arms get byte-identical prompts: the conversation nonces are derived from
`--nonce-seed`, the round and the request slot. The same completion budget
goes to every arm. A server that answers with a different number of tokens
shows up in the report as short requests; outputs that differ between arms
are counted but not a failure (a different quantization or batched numerics
changes greedy text).

Host safety goes through `tools/bench-guard.sh`. Run the whole sweep under it
(`tools/bench-guard.sh python3 bench/competitors/sweep_arms.py ...`) so one
model lock covers all arms and swap-outs past 256 MiB are reported at the end.
Before every arm starts, this driver also runs `bench-guard.sh check`: a model
process that is not ours (another server, a bench probe, a leaked arm) refuses
the run with exit 3 instead of measuring a busy host. A guard script without a
`check` mode only has the start-of-run check of its wrapper; the report says
so. Every arm port must be free before its start and closed after its stop.

Arms file (JSON):

    {"model": "qwen4-35b",
     "arms": [{"name": "tachyon", "command": "tachyon-cli serve --addr 127.0.0.1:9000",
               "base_url": "http://127.0.0.1:9000/v1"}, ...]}

Per arm: `name`, `command` (split like a shell line, no shell is used;
`${VAR}` is expanded from the environment and `{port}` from `base_url`),
`base_url` (loopback only), optional `model` (served model name),
`ready_path` (default `/models`, appended to `base_url`), `ready_timeout_s`
(default 600), `prime` (default true: one 1-token chat request after the
server answers, for engines that load the model on first use),
`stop_grace_s` (SIGTERM to SIGKILL, default 30), `env` (extra environment,
`${VAR}` expanded; names with KEY, TOKEN, SECRET or PASSWORD are redacted in
the report).

usage: sweep_arms.py --arms FILE --out DIR [--label sweep] [--rounds 6]
         [--concurrency 1,2,4,8] [--sweep-tokens 256] [--nonce-seed TEXT]
         [--plan-mb MiB] [--force] [--settle-s 5] [--dry-run]

Exit codes: 0 done, 2 usage, 3 the host guard refused, 4 an arm failed to
start, answer or finish a round (the partial report is still written).
"""

import argparse
import http.client
import json
import os
import re
import shlex
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.parse

import http_bench as hb

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
BENCH = os.path.join(HERE, "http_bench.py")
GUARD = os.path.join(REPO, "tools", "bench-guard.sh")
SECRET = re.compile(r"KEY|TOKEN|SECRET|PASSWORD", re.I)


class SweepError(Exception):
    """An arm could not be started, did not answer, or failed a round."""


class GuardRefused(Exception):
    """tools/bench-guard.sh refused the host."""


# ---------------------------------------------------------------- arms file


class Arm:
    def __init__(self, spec, default_model):
        for key in ("name", "command", "base_url"):
            if not spec.get(key):
                raise ValueError(f"arm needs {key!r}: {spec!r}")
        self.name = str(spec["name"])
        if not re.fullmatch(r"[A-Za-z0-9._-]+", self.name):
            raise ValueError(f"arm name {self.name!r} must match [A-Za-z0-9._-]+")
        url = urllib.parse.urlparse(spec["base_url"])
        if url.hostname not in ("127.0.0.1", "localhost", "::1") or not url.port:
            raise ValueError(f"arm {self.name}: base_url must be a loopback URL with a port")
        self.base_url = spec["base_url"].rstrip("/")
        self.host, self.port = url.hostname, url.port
        self.model = spec.get("model") or default_model
        if not self.model:
            raise ValueError(f"arm {self.name}: no model (set it on the arm or the file)")
        self.ready_path = spec.get("ready_path", "/models")
        self.ready_timeout_s = float(spec.get("ready_timeout_s", 600))
        self.prime = bool(spec.get("prime", True))
        self.stop_grace_s = float(spec.get("stop_grace_s", 30))
        self.env = {k: os.path.expandvars(str(v)) for k, v in (spec.get("env") or {}).items()}
        raw = spec["command"]
        self.argv = [self._expand(w) for w in (shlex.split(raw) if isinstance(raw, str) else raw)]
        self.unexpanded = [w for w in self.argv + list(self.env.values()) if re.search(r"\$\{?\w+", w)]

    def _expand(self, word):
        return os.path.expandvars(word).replace("{port}", str(self.port))

    def describe(self):
        env = {k: ("<redacted>" if SECRET.search(k) else v) for k, v in self.env.items()}
        return {"name": self.name, "argv": self.argv, "env": env, "base_url": self.base_url,
                "model": self.model}


def load_arms(path):
    with open(path) as f:
        spec = json.load(f)
    arms = [Arm(a, spec.get("model")) for a in spec.get("arms", [])]
    if len(arms) < 1:
        raise ValueError("the arms file lists no arm")
    names = [a.name for a in arms]
    if len(set(names)) != len(names):
        raise ValueError("arm names must be unique")
    ports = [a.port for a in arms]
    if len(set(ports)) != len(ports):
        raise ValueError("arms must use distinct ports (one runs at a time, but a leaked "
                         "arm must never be mistaken for the next one)")
    return arms


# ----------------------------------------------------------------- schedule


def rotation_order(names, rnd):
    """Arm order of round `rnd` (0-based): rotate every second round, reverse every odd one.

    Over 2 * len(names) rounds each arm sits in each position equally often;
    for two arms the order is A B, B A, B A, A B (ABBA blocks).
    """
    n = len(names)
    k = (rnd // 2) % n
    order = names[k:] + names[:k]
    return order[::-1] if rnd % 2 else list(order)


def schedule(names, rounds):
    return [rotation_order(names, r) for r in range(rounds)]


def position_counts(order):
    """{arm: [times at position 0, 1, ...]} for a schedule."""
    n = len(order[0])
    counts = {name: [0] * n for name in order[0]}
    for rnd in order:
        for pos, name in enumerate(rnd):
            counts[name][pos] += 1
    return counts


def is_balanced(order):
    return all(len(set(c)) == 1 for c in position_counts(order).values())


def rotate_levels(levels, rnd):
    k = rnd % len(levels)
    return levels[k:] + levels[:k]


# -------------------------------------------------------------------- guard


def guard_supports_check(script):
    try:
        with open(script) as f:
            return "check|sample|run)" in f.read()
    except OSError:
        return False


def guard_check(script, plan_mb, force, run=subprocess.run):
    """Run `bench-guard.sh check`; raise GuardRefused when it refuses the host.

    Returns a record for the report. A script that is missing refuses; a
    script without a `check` mode (before the shared preflight) is recorded as
    "start-only" so the report does not claim a check that did not happen.
    """
    if not os.path.isfile(script):
        raise GuardRefused(f"guard script {script} not found")
    if not guard_supports_check(script):
        return {"mode": "start-only", "ok": True,
                "note": "bench-guard.sh has no check mode; only its start-of-run check applies"}
    argv = [script, "check", "--json", "--plan-mb", str(int(plan_mb))]
    if force:
        argv.append("--force")
    proc = run(argv, capture_output=True, text=True)
    record = None
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                record = json.loads(line)
                break
            except ValueError:
                continue
    if proc.returncode != 0 or not (record or {}).get("ok"):
        reasons = (record or {}).get("refusals") or [proc.stderr.strip() or "preflight failed"]
        raise GuardRefused("; ".join(str(r) for r in reasons))
    record["mode"] = "check"
    return record


# --------------------------------------------------------------- arm lifecycle


def port_open(host, port, timeout=0.5):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def http_get(arm, path, timeout=5):
    conn = http.client.HTTPConnection(arm.host, arm.port, timeout=timeout)
    try:
        conn.request("GET", urllib.parse.urlparse(arm.base_url).path + path)
        resp = conn.getresponse()
        resp.read()
        return resp.status
    finally:
        conn.close()


def start_arm(arm, log_path):
    if port_open(arm.host, arm.port):
        raise SweepError(f"{arm.name}: port {arm.port} already answers before the start; "
                         "a stray server would be measured as this arm")
    env = dict(os.environ)
    env.update(arm.env)
    log = open(log_path, "ab")
    try:
        try:
            proc = subprocess.Popen(arm.argv, stdout=log, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, env=env, start_new_session=True)
        except OSError as e:
            raise SweepError(f"{arm.name}: cannot start {arm.argv[0]!r}: {e}") from e
    finally:
        log.close()
    return proc


def log_tail(path, n=12):
    try:
        with open(path, errors="replace") as f:
            return "".join(f.readlines()[-n:]).strip()
    except OSError:
        return ""


def wait_ready(arm, proc, log_path, clock=time.monotonic, sleep=time.sleep):
    """Poll until the server answers; fail fast when the process exits. Returns seconds."""
    t0 = clock()
    deadline = t0 + arm.ready_timeout_s
    while True:
        code = proc.poll()
        if code is not None:
            raise SweepError(f"{arm.name}: exited with {code} before it was ready\n"
                             + log_tail(log_path))
        try:
            if http_get(arm, arm.ready_path) == 200:
                break
        except (OSError, http.client.HTTPException):
            pass
        if clock() > deadline:
            raise SweepError(f"{arm.name}: not ready after {arm.ready_timeout_s:.0f} s\n"
                             + log_tail(log_path))
        sleep(0.25)
    if arm.prime:
        body = json.dumps({"model": arm.model, "max_tokens": 1, "stream": False,
                           "messages": [{"role": "user", "content": "Say ok."}],
                           "chat_template_kwargs": {"enable_thinking": False}})
        conn = http.client.HTTPConnection(arm.host, arm.port,
                                          timeout=max(60.0, deadline - clock()))
        try:
            conn.request("POST", urllib.parse.urlparse(arm.base_url).path + "/chat/completions",
                         body, {"content-type": "application/json", "authorization": "Bearer local"})
            resp = conn.getresponse()
            resp.read()
            if resp.status != 200:
                raise SweepError(f"{arm.name}: the priming request returned HTTP {resp.status}")
        except (OSError, http.client.HTTPException) as e:
            raise SweepError(f"{arm.name}: the priming request failed: {e}") from e
        finally:
            conn.close()
    return clock() - t0


def stop_arm(arm, proc):
    """SIGTERM the process group, SIGKILL after `grace_s`; the port must close."""
    if proc is None:
        return
    pgid = None
    try:
        pgid = os.getpgid(proc.pid)
    except OSError:
        pass

    def kill(sig):
        try:
            os.killpg(pgid, sig) if pgid else proc.send_signal(sig)
        except (OSError, ProcessLookupError):
            pass

    kill(signal.SIGTERM)
    try:
        proc.wait(arm.stop_grace_s)
    except subprocess.TimeoutExpired:
        kill(signal.SIGKILL)
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            raise SweepError(f"{arm.name}: pid {proc.pid} did not exit after SIGKILL")
    # Children that outlive the leader (a launcher script) share its group.
    kill(signal.SIGKILL)
    deadline = time.monotonic() + 10
    while port_open(arm.host, arm.port):
        if time.monotonic() > deadline:
            raise SweepError(f"{arm.name}: port {arm.port} still open after the stop")
        time.sleep(0.2)


# -------------------------------------------------------------------- rounds


def run_bench(arm, proc, args, rnd, out_dir):
    """One http_bench sweep pass against the running arm; returns (rows, rc, output)."""
    label = f"{arm.name}-r{rnd + 1}"
    bench_out = os.path.join(out_dir, "rounds")
    cmd = [sys.executable, BENCH, "--base-url", arm.base_url, "--model", arm.model,
           "--label", label, "--out", bench_out, "--arms", "sweep",
           "--concurrency", ",".join(str(x) for x in rotate_levels(args.levels, rnd)),
           "--sweep-reps", "1", "--sweep-tokens", str(args.sweep_tokens),
           "--server-pid", str(proc.pid), "--nonce-seed", f"{args.nonce_seed}-r{rnd + 1}"]
    done = subprocess.run(cmd, capture_output=True, text=True)
    rows = []
    path = os.path.join(bench_out, label + ".json")
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
        rows = (data.get("arms", {}).get("sweep") or {}).get("rows", [])
    return rows, done.returncode, (done.stdout + done.stderr)[-2000:]


def arm_summary(rows, rounds_done):
    """http_bench's per-level summary over the measured rows of every round."""
    measured = []
    for r in rows:
        if r["warmup"]:
            continue
        measured.append(r)
    summary = hb.sweep_summary(measured)
    for s in summary:
        agg = [r["aggregate_tok_s"] for r in measured
               if r["concurrency"] == s["concurrency"] and r["aggregate_tok_s"] is not None
               and r["ok"] == r["requests"] and not r["swap_invalid"]]
        s["aggregate_tok_s_stdev"] = round(statistics.pstdev(agg), 3) if len(agg) > 1 else None
    return summary


def output_agreement(by_arm, base):
    """Per arm and level: requests whose text equals the first arm's, over those compared."""
    ref = {}
    for r in by_arm.get(base, []):
        if r["warmup"]:
            continue
        for k, q in enumerate(r["requests_detail"]):
            if q.get("ok") and q.get("text_sha"):
                ref[(r["round"], r["concurrency"], k)] = q["text_sha"]
    out = {}
    for name, rows in by_arm.items():
        if name == base:
            continue
        for r in rows:
            if r["warmup"]:
                continue
            for k, q in enumerate(r["requests_detail"]):
                key = (r["round"], r["concurrency"], k)
                if key in ref and q.get("ok") and q.get("text_sha"):
                    cell = out.setdefault(name, {}).setdefault(r["concurrency"], [0, 0])
                    cell[1] += 1
                    cell[0] += int(q["text_sha"] == ref[key])
    return out


def build_report(args, arms, order, state):
    names = [a.name for a in arms]
    by_arm = {n: state["rows"].get(n, []) for n in names}
    report = {
        "label": args.label,
        "kind": "interleaved engine sweep",
        "claim_grade": args.rounds >= 6 and args.rounds % 2 == 0 and not state.get("aborted")
        and all(state["rounds_done"].get(n, 0) == args.rounds for n in names),
        "rounds_planned": args.rounds,
        "levels": args.levels,
        "sweep_tokens": args.sweep_tokens,
        "nonce_seed": args.nonce_seed,
        "order": order,
        "position_balanced": is_balanced(order),
        "guard": {"script": "tools/bench-guard.sh", "modes": sorted(set(
            g.get("mode", "?") for g in state["guards"])), "checks": len(state["guards"])},
        "arms": {},
    }
    for a in arms:
        rows = by_arm[a.name]
        report["arms"][a.name] = {
            **a.describe(),
            "rounds_done": state["rounds_done"].get(a.name, 0),
            "ready_s": state["ready"].get(a.name, []),
            "summary": arm_summary(rows, state["rounds_done"].get(a.name, 0)),
            "rows": rows,
        }
    if names:
        report["output_agreement_vs"] = names[0]
        report["output_agreement"] = {
            n: {str(k): v for k, v in lv.items()}
            for n, lv in output_agreement(by_arm, names[0]).items()}
    if state.get("aborted"):
        report["aborted"] = state["aborted"]
    return report


def render_markdown(report):
    names = list(report["arms"])
    lines = [f"# Engine sweep: {report['label']}", ""]
    lines.append(
        f"{len(names)} arm(s) ({', '.join(f'`{n}`' for n in names)}), "
        f"{report['rounds_planned']} rounds; levels "
        f"{', '.join(str(x) for x in report['levels'])}; {report['sweep_tokens']} completion "
        "tokens per request; identical prompts for every arm. Each round starts the engine, runs "
        "one warmup and one measured pass per level and stops it; the arm order rotates "
        "(" + "; ".join(" ".join(o) for o in report["order"][:4]) + ("; ..." if len(report["order"]) > 4 else "") + "). "
        "Client-side timing on one host. Aggregate tok/s is completion tokens over wall time, "
        "prefill included.")
    lines.append("")
    if not report["claim_grade"]:
        lines += ["**Not a measurement for a performance claim**: fewer than 6 rounds, an odd "
                  "round count, an unfinished arm or an aborted run.", ""]
    if not report["position_balanced"]:
        lines += ["Arm positions are not balanced over these rounds (use a multiple of "
                  f"{2 * len(names)} rounds), so order effects are not fully cancelled.", ""]
    if "start-only" in report["guard"]["modes"]:
        lines += ["Host guard: `bench-guard.sh` has no `check` mode here, so only the check of "
                  "its wrapper at the start of the run applied between arms.", ""]
    levels = report["levels"]
    base = names[0]
    for level in sorted(levels):
        lines += [f"## concurrency {level}", "",
                  "| arm | valid rounds | aggregate tok/s median (min..max) | vs first arm | "
                  "TTFT p50 ms | TTFT p99 ms (n) | ITL p50 ms | ITL p99 ms (n) | chunks/token | "
                  "peak RSS MB | swap-outs (pages) |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        ref = None
        cells = {}
        for n in names:
            cells[n] = next((s for s in report["arms"][n]["summary"]
                             if s["concurrency"] == level), None)
        if cells[base] and cells[base]["aggregate_tok_s_median"]:
            ref = cells[base]["aggregate_tok_s_median"]
        notes = []
        for n in names:
            s = cells[n]
            if s is None:
                lines.append(f"| {n} | 0/0 | - | - | - | - | - | - | - | - | - |")
                continue
            total = s["rounds"] + s["invalid_rounds"]
            rounds = f"{s['rounds']}/{total}" + (" INVALID" if s["invalid_rounds"] else "")
            agg, ratio = "-", "-"
            if s["aggregate_tok_s_median"] is not None:
                agg = (f"{s['aggregate_tok_s_median']:.1f} "
                       f"({s['aggregate_tok_s_min']:.1f}..{s['aggregate_tok_s_max']:.1f})")
                if ref:
                    ratio = f"{s['aggregate_tok_s_median'] / ref:.2f}x"
            lines.append("| " + " | ".join([
                n, rounds, agg, ratio, hb.number(s["ttft_p50_ms"]),
                f"{hb.number(s['ttft_p99_ms'])} ({s['ttft_n']})", hb.number(s["itl_p50_ms"]),
                f"{hb.number(s['itl_p99_ms'])} ({s['itl_n']})",
                hb.number(s["chunks_per_token"], 2), hb.number(s["rss_peak_mb"], 0),
                str(s["swapouts"])]) + " |")
            if s["invalid_rounds"]:
                notes.append(f"{n}: {s['invalid_rounds']} of {total} rounds left out "
                             f"({s['invalid_request_rounds']} with a failed or incomplete "
                             f"request, {s['invalid_swap_rounds']} with more than "
                             f"{hb.SWAP_LIMIT_BYTES >> 20} MiB of swap-outs).")
            if s["short_requests"]:
                notes.append(f"{n}: {s['short_requests']} request(s) stopped before "
                             f"{report['sweep_tokens']} tokens.")
            if s["chunks_per_token"] is not None and s["chunks_per_token"] < 0.95:
                notes.append(f"{n}: {s['chunks_per_token']:.2f} chunks per token, so ITL is per "
                             "chunk, not per token.")
        agree = report.get("output_agreement", {})
        for n in names[1:]:
            cell = (agree.get(n) or {}).get(str(level))
            if cell:
                notes.append(f"{n}: {cell[0]} of {cell[1]} outputs equal `{base}`'s text "
                             "(information, not a validity check).")
        lines += [""] + [f"- {x}" for x in notes] + ([""] if notes else [])
    lines += ["## Engine start", "",
              "| arm | rounds | ready after (median s) |", "|---|---:|---:|"]
    for n in names:
        ready = report["arms"][n]["ready_s"]
        lines.append(f"| {n} | {report['arms'][n]['rounds_done']} | "
                     f"{hb.number(statistics.median(ready) if ready else None)} |")
    lines += ["", "(n) is the number of samples behind a percentile; TTFT has one per request, "
              "so its p99 is close to the maximum at small n. ITL is per streamed chunk.", ""]
    if report.get("aborted"):
        lines += [f"**Aborted:** {report['aborted']}", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------- driver


def parse_levels(text):
    levels = []
    for part in text.split(","):
        if part.strip():
            n = int(part)
            if n < 1:
                raise ValueError("--concurrency levels must be positive")
            if n not in levels:
                levels.append(n)
    if not levels:
        raise ValueError("--concurrency needs at least one level")
    return levels


def run_sweep(args, arms, guard=guard_check):
    """Run every round; returns (report, exit code). Always stops the arm it started."""
    names = [a.name for a in arms]
    order = schedule(names, args.rounds)
    by_name = {a.name: a for a in arms}
    os.makedirs(os.path.join(args.out, "logs"), exist_ok=True)
    state = {"rows": {n: [] for n in names}, "rounds_done": {n: 0 for n in names},
             "ready": {n: [] for n in names}, "guards": [], "aborted": None}
    code = 0
    proc = None
    arm = None

    def on_term(signum, frame):
        raise KeyboardInterrupt

    old = signal.signal(signal.SIGTERM, on_term)
    try:
        for rnd, arm_names in enumerate(order):
            for name in arm_names:
                arm = by_name[name]
                print(f"[sweep] round {rnd + 1}/{args.rounds} arm {name}", flush=True)
                try:
                    state["guards"].append(guard(args.guard, args.plan_mb, args.force))
                except GuardRefused as e:
                    state["aborted"] = f"host guard refused before {name} round {rnd + 1}: {e}"
                    code = 3
                    break
                log_path = os.path.join(args.out, "logs", f"{name}-r{rnd + 1}.log")
                try:
                    proc = start_arm(arm, log_path)
                    state["ready"][name].append(round(wait_ready(arm, proc, log_path), 2))
                    rows, rc, tail = run_bench(arm, proc, args, rnd, args.out)
                    if proc.poll() is not None:
                        raise SweepError(f"{name}: exited with {proc.returncode} during the "
                                         "round\n" + log_tail(log_path))
                    if rc != 0:
                        raise SweepError(f"{name}: http_bench exited with {rc}\n{tail}")
                    for r in rows:
                        r = dict(r, round=rnd + 1 if not r["warmup"] else 0)
                        state["rows"][name].append(r)
                    state["rounds_done"][name] += 1
                except SweepError as e:
                    state["aborted"] = f"round {rnd + 1}: {e}"
                    code = 4
                finally:
                    try:
                        stop_arm(arm, proc)
                    except SweepError as e:
                        state["aborted"] = (state["aborted"] or "") + f" | stop: {e}"
                        code = code or 4
                    proc = None
                if code:
                    break
                time.sleep(args.settle_s)
            if code:
                break
    except KeyboardInterrupt:
        state["aborted"] = "interrupted"
        code = 130
        if proc is not None:
            try:
                stop_arm(arm, proc)
            except SweepError:
                pass
    finally:
        signal.signal(signal.SIGTERM, old)
    report = build_report(args, arms, order, state)
    return report, code


def write_report(report, out):
    path = os.path.join(out, f"{report['label']}.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=1)
    with open(os.path.join(out, f"{report['label']}.md"), "w") as f:
        f.write(render_markdown(report))
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arms", required=True, help="arms file (JSON)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="sweep")
    ap.add_argument("--rounds", type=int, default=6,
                    help="rounds per arm (even; at least 6 for a claim)")
    ap.add_argument("--concurrency", default="1,2,4,8")
    ap.add_argument("--sweep-tokens", type=int, default=256)
    ap.add_argument("--nonce-seed", default="sweep")
    ap.add_argument("--plan-mb", type=int, default=0,
                    help="refuse when free memory is below this many MiB (guard check)")
    ap.add_argument("--force", action="store_true", help="pass --force to the guard check")
    ap.add_argument("--guard", default=GUARD, help=argparse.SUPPRESS)
    ap.add_argument("--settle-s", type=float, default=5.0,
                    help="pause after an arm stops, so the OS reclaims its memory")
    ap.add_argument("--allow-short", action="store_true",
                    help="allow fewer than 6 rounds (smoke test; the report says it is not a claim)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the schedule and the commands, start nothing")
    args = ap.parse_args(argv)
    try:
        args.levels = parse_levels(args.concurrency)
        arms = load_arms(args.arms)
    except (ValueError, OSError) as e:
        ap.error(str(e))
    if args.rounds < 1 or (args.rounds % 2 and len(arms) > 1):
        ap.error("--rounds must be even with more than one arm (ABBA blocks)")
    if args.rounds < 6 and not args.allow_short:
        ap.error("--rounds must be at least 6 (an even count of at least 5, CONTRIBUTING.md); "
                 "--allow-short is for smoke tests")
    if args.sweep_tokens < 1:
        ap.error("--sweep-tokens must be at least 1")
    bad = [w for a in arms for w in a.unexpanded]
    if bad:
        ap.error(f"unset environment variable in an arm: {bad[0]}")
    order = schedule([a.name for a in arms], args.rounds)
    if args.dry_run:
        for rnd, o in enumerate(order):
            print(f"round {rnd + 1}: {' -> '.join(o)}  levels "
                  f"{','.join(str(x) for x in rotate_levels(args.levels, rnd))}")
        for a in arms:
            print(f"{a.name}: {' '.join(shlex.quote(w) for w in a.argv)}  [{a.base_url}]")
        print(f"position balanced: {is_balanced(order)}")
        return 0
    os.makedirs(args.out, exist_ok=True)
    report, code = run_sweep(args, arms)
    path = write_report(report, args.out)
    print(f"[sweep] report {path}" + (f" ABORTED: {report['aborted']}" if report.get("aborted") else ""),
          flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
