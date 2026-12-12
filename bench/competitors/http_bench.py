#!/usr/bin/env python3
"""Engine-agnostic latency/throughput bench over the OpenAI Chat Completions API.

Every engine gets the same requests: streamed chat completions, thinking off,
a unique nonce at the start of each conversation so no prefix cache hits by
accident. Timing is client-side: TTFT is the first delta that carries text,
decode rate is (completion_tokens - 1) / (last delta - first delta).

`tools/bench-guard.sh` refuses the run while another model process holds the
host or free memory is below `--plan-mb` (`--force` records the override);
during the run it samples swap-outs and GPU utilization, and an arm that
swapped more than 256 MiB is marked invalid. Sustained swap-out aborts the run
with exit code 3 so the caller can stop the server.

The long-prompt arms (ttft, agent, long) take their context from the repo's
Rust sources at run time, so compare engines on the same checkout: a changed
tree changes the prompt text and its token count.

The sweep arm sends one prompt and one completion budget at `--concurrency`
levels (1,2,4,8 by default) for `--sweep-reps` measured rounds. Rounds are
interleaved across levels (the starting level rotates), so thermal drift and
background load hit every level equally, and each level gets one warmup pass
before the measured rounds. Use a `--sweep-reps` that is a multiple of the
number of levels, otherwise some levels lead more rounds than others. It
reports aggregate tok/s, per-request TTFT and inter-delta latency (ITL) as
p50/p99, plus server peak RSS (only with `--server-pid`) and swap delta, to
`<label>.json` and a Markdown table at `<label>.md`.

A round is invalid, and left out of the median like a failed one, when a
request failed, a stream ended without `[DONE]` or a finish reason, a request
produced no tokens, or the host swapped out more than 256 MiB during the
round (the limit in CONTRIBUTING.md). The table shows valid/total rounds per
level and the sample count behind every percentile. TTFT has one sample per
request, so with the default 5 rounds a level has 5 x concurrency samples and
its p99 is close to the maximum; read it as the worst case seen, or raise
`--sweep-reps`. ITL is the gap between successive streamed text deltas, i.e.
per SSE chunk, not per token: an engine that sends several tokens per chunk
(speculative decoding, detokenizer hold-back) shows a different ITL for the
same decode speed, so ITL is only comparable between servers that stream one
token per chunk. The table reports chunks per completion token to make that
visible. Numbers are one run on one host. This script ran no baseline: to
compare engines (mlx-lm, llama.cpp, ...) use `sweep_arms.py`, which starts
each engine in turn, runs one round per start and rotates the order (see
bench/competitors/README.md); engines cannot be interleaved in one process.

usage: http_bench.py --base-url http://127.0.0.1:9000/v1 --model qwen4-35b \
         --label tachyon --out DIR \
         [--arms decode,decode_sampled,decode_code,ttft,agent,concurrent,long,sweep] \
         [--concurrency 1,2,4,8] [--sweep-reps 5] [--sweep-tokens 256] \
         [--server-pid PID] [--nonce-seed TEXT] [--plan-mb MiB] [--force]
"""

import argparse
import hashlib
import http.client
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

sys.path.insert(0, os.path.join(REPO, "tools"))
import bench_guard  # the one host preflight, shared with the Rust probes

ESSAY = (
    "Write a long, detailed essay about the history of the printing press, "
    "from woodblock printing to modern offset presses. Use many paragraphs."
)


CODE = '''\
use std::collections::VecDeque;

pub struct RateLimiter {
    window_ms: u64,
    limit: usize,
    hits: VecDeque<u64>,
}

impl RateLimiter {
    pub fn new(window_ms: u64, limit: usize) -> Self {
        Self { window_ms, limit, hits: VecDeque::with_capacity(limit) }
    }

    pub fn allow(&mut self, now_ms: u64) -> bool {
        while let Some(&t) = self.hits.front() {
            if now_ms.saturating_sub(t) >= self.window_ms {
                self.hits.pop_front();
            } else {
                break;
            }
        }
        if self.hits.len() < self.limit {
            self.hits.push_back(now_ms);
            true
        } else {
            false
        }
    }

    pub fn remaining(&self) -> usize {
        self.limit - self.hits.len()
    }

    pub fn reset(&mut self) {
        self.hits.clear();
    }
}
'''

CODE_TASK = (
    "Rewrite the following Rust code with a doc comment on the struct and on "
    "every method. Return the complete file in one code block and nothing "
    "else.\n\n```rust\n" + CODE + "```"
)


class Abort(Exception):
    pass


def swapouts():
    """Cumulative swap-outs (0 when the host cannot say); the guard owns the read."""
    return bench_guard.sample()["swapouts"] or 0


class SwapWatch(threading.Thread):
    """Abort on sustained swap-out and keep every sample for the guard record."""

    def __init__(self, rate=2000, n=3, period=2.0):
        super().__init__(daemon=True)
        self.rate, self.n, self.period = rate, n, period
        self.tripped = None
        self._start = time.monotonic()
        self._first = bench_guard.sample()
        self.samples = [{"t_s": 0.0, "swapouts": self._first["swapouts"],
                         "gpu_util": self._first["gpu_util"]}]
        # Not `_stop`: Thread.join() calls its own `_stop()` on Python 3.12 and
        # earlier, so an Event under that name makes join() raise TypeError.
        self._halt = threading.Event()

    def run(self):
        last, hot = self._first["swapouts"] or 0, 0
        while not self._halt.wait(self.period):
            cur = bench_guard.sample()
            self.samples.append({"t_s": round(time.monotonic() - self._start, 3),
                                 "swapouts": cur["swapouts"],
                                 "gpu_util": cur["gpu_util"]})
            if cur["swapouts"] is None:
                continue
            r = (cur["swapouts"] - last) / self.period
            last = cur["swapouts"]
            hot = hot + 1 if r > self.rate else 0
            if hot >= self.n:
                self.tripped = f"swapout {r:.0f} pages/s for {self.n} samples"
                return

    def stop(self):
        self._halt.set()
        self.join(timeout=2.0)


def swap_invalid(pages, page_bytes=None):
    """True when `pages` swapped-out pages exceed the invalid-run limit.

    The limit (256 MiB, CONTRIBUTING.md) lives in `bench_guard.swap_invalid`.
    """
    return bench_guard.swap_invalid(pages, page_bytes or os.sysconf("SC_PAGE_SIZE"))[0]


SWAP_LIMIT_BYTES = bench_guard.SWAP_LIMIT_BYTES


class RssPeak(threading.Thread):
    def __init__(self, pid, period=0.5):
        super().__init__(daemon=True)
        self.pid, self.period, self.peak = pid, period, rss_kb(pid)
        self._halt = threading.Event()

    def run(self):
        while not self._halt.wait(self.period):
            self.peak = max(self.peak, rss_kb(self.pid))

    def take(self):
        p, self.peak = self.peak, rss_kb(self.pid)
        return p

    def stop(self):
        self._halt.set()


def rss_kb(pid):
    """RSS of `pid` and all its descendants, in KiB."""
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,rss="], capture_output=True, text=True).stdout
    kids, rss = {}, {}
    for line in out.splitlines():
        try:
            p, pp, r = (int(x) for x in line.split())
        except ValueError:
            continue
        kids.setdefault(pp, []).append(p)
        rss[p] = r
    total, stack = 0, [pid]
    while stack:
        p = stack.pop()
        total += rss.get(p, 0)
        stack += kids.get(p, [])
    return total


def filler(chars):
    """Deterministic code context: the repo's Rust sources in path order."""
    parts, n = [], 0
    root = os.path.join(REPO, "rust")
    paths = []
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in ("target", "gen", "ui", "node_modules"))
        paths += [os.path.join(d, f) for f in sorted(files) if f.endswith(".rs")]
    for p in paths:
        with open(p, encoding="utf-8", errors="replace") as f:
            body = f.read()
        chunk = f"// file: {os.path.relpath(p, REPO)}\n{body}\n"
        parts.append(chunk)
        n += len(chunk)
        if n >= chars:
            break
    return "".join(parts)[:chars]


class Client:
    def __init__(self, base_url, model, watch, timeout=900):
        u = urllib.parse.urlparse(base_url)
        self.host, self.port, self.prefix = u.hostname, u.port, u.path.rstrip("/")
        self.model, self.watch, self.timeout = model, watch, timeout

    def chat(self, messages, max_tokens, greedy=True, extra=None, itl=False):
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if greedy:
            body["temperature"] = 0.0
        else:
            body.update({"temperature": 1.0, "top_p": 0.95, "top_k": 20})
        # Explicit, so neither engine applies its own default penalties.
        body.update({"presence_penalty": 0.0, "frequency_penalty": 0.0})
        body.update(extra or {})
        t0 = time.perf_counter()
        try:
            return self._stream(body, t0, itl)
        except Abort:
            raise
        except (OSError, http.client.HTTPException) as e:
            return {"ok": False, "status": None, "error": f"{type(e).__name__}: {e}",
                    "total_s": time.perf_counter() - t0}

    def _stream(self, body, t0, itl=False):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        conn.request("POST", self.prefix + "/chat/completions", json.dumps(body),
                     {"content-type": "application/json", "authorization": "Bearer local"})
        resp = conn.getresponse()
        if resp.status != 200:
            err = resp.read().decode("utf-8", "replace")[:400]
            conn.close()
            return {"ok": False, "status": resp.status, "error": err, "total_s": time.perf_counter() - t0}
        stamps = []
        chunks, text, usage, finish = 0, [], None, None
        saw_done = False
        while True:
            if self.watch.tripped:
                conn.close()
                raise Abort(self.watch.tripped)
            line = resp.readline()
            if not line:
                break
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                saw_done = True
                break
            try:
                ev = json.loads(data)
            except ValueError:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = (d.get("content") or "") + (d.get("reasoning_content") or d.get("reasoning") or "")
                if piece:
                    stamps.append(time.perf_counter())
                    chunks += 1
                    text.append(piece)
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
        conn.close()
        t_end = time.perf_counter()
        first = stamps[0] if stamps else None
        last = stamps[-1] if stamps else None
        out = "".join(text)
        ctoks = (usage or {}).get("completion_tokens")
        n = ctoks if ctoks else chunks
        rate = (n - 1) / (last - first) if first and last and last > first and n > 1 else None
        # A dropped connection or an SSE error event also ends the loop; only a
        # terminal event plus at least one token counts as a finished request.
        problem = None
        if not (saw_done or finish):
            problem = "stream ended without [DONE] or finish_reason"
        elif not n:
            problem = "stream finished with no completion tokens"
        result = {
            "ok": problem is None,
            "error": problem,
            "ttft_s": (first - t0) if first else None,
            "total_s": t_end - t0,
            "prompt_tokens": (usage or {}).get("prompt_tokens"),
            "completion_tokens": ctoks,
            "chunks": chunks,
            "decode_tok_s": rate,
            "finish": finish,
            "text_sha": hashlib.sha256(out.encode()).hexdigest()[:16],
            "text_head": out[:160],
            "text_full": out,
        }
        if itl:
            result["itl_s"] = [b - a for a, b in zip(stamps, stamps[1:])]
        return result


def nonce(seed=None, *parts):
    """A unique conversation marker; with `seed` it is a function of `parts`.

    A seeded nonce lets several servers receive byte-identical prompts for the
    same (round, concurrency, request) slot; sweep_arms.py relies on it.
    """
    if seed is None:
        return f"Session {uuid.uuid4().hex[:12]}."
    key = ":".join([str(seed)] + [str(p) for p in parts])
    return f"Session {hashlib.sha256(key.encode()).hexdigest()[:12]}."


def arm_decode(c, greedy, reps, task=ESSAY):
    rows = []
    for i in range(reps + 1):
        r = c.chat([{"role": "system", "content": nonce()},
                    {"role": "user", "content": task}], 256, greedy=greedy)
        r["rep"] = "warmup" if i == 0 else i
        rows.append(r)
    return rows


def arm_ttft(c, sizes, reps):
    rows = []
    for chars in sizes:
        ctx = filler(chars)
        for i in range(reps):
            r = c.chat([{"role": "system", "content": nonce() + "\n\n" + ctx},
                        {"role": "user", "content": "Name one function defined above."}], 8)
            r.update({"rep": i + 1, "chars": chars})
            rows.append(r)
    return rows


def arm_agent(c, chars, series):
    rows = []
    ctx = filler(chars)
    qs = ["List three functions defined above and what they do, briefly.",
          "Now pick one of them and point out a possible edge case.",
          "Summarize the edge case in one sentence."]
    for s in range(series):
        msgs = [{"role": "system", "content": nonce() + "\n\n" + ctx}]
        for t, q in enumerate(qs):
            msgs.append({"role": "user", "content": q})
            r = c.chat(msgs, 64)
            r.update({"series": s + 1, "turn": t + 1})
            rows.append(r)
            msgs.append({"role": "assistant", "content": r.get("text_full", "")})
    return rows


def arm_concurrent(c, n, reps):
    rows = []
    for rep in range(reps):
        res = [None] * n
        def go(k):
            res[k] = c.chat([{"role": "system", "content": nonce(seed, rnd, level, k)},
                             {"role": "user", "content": ESSAY}], 256)
        t0 = time.perf_counter()
        ts = [threading.Thread(target=go, args=(k,)) for k in range(n)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        wall = time.perf_counter() - t0
        toks = sum((r or {}).get("completion_tokens") or 0 for r in res)
        rows.append({"rep": rep + 1, "n": n, "wall_s": wall, "tokens": toks,
                     "aggregate_tok_s": toks / wall if wall else None,
                     "per_request": res})
    return rows


def percentile(xs, q):
    """Linear-interpolated quantile of the non-None values."""
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def ms(v):
    return None if v is None else round(v * 1e3, 3)


def number(v, nd=1):
    return "-" if v is None else f"{v:.{nd}f}"


def request_digest(r):
    return {k: r.get(k) for k in ("ok", "error", "status", "ttft_s", "total_s",
                                  "prompt_tokens", "completion_tokens", "chunks",
                                  "decode_tok_s", "itl_s", "finish", "text_sha")}


def arm_sweep(c, levels, reps, tokens, rss=None, seed=None):
    """One prompt and token budget at each concurrency; rounds interleaved."""
    rows = []

    def run_round(level, rnd, warmup):
        res = [None] * level

        def go(k):
            res[k] = c.chat([{"role": "system", "content": nonce(seed, rnd, level, k)},
                             {"role": "user", "content": ESSAY}], tokens, itl=True)

        s0 = swapouts()
        t0 = time.perf_counter()
        ts = [threading.Thread(target=go, args=(k,)) for k in range(level)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        if c.watch.tripped:
            raise Abort(c.watch.tripped)
        wall = time.perf_counter() - t0
        good = [r for r in res if r and r.get("ok")]
        toks = sum(r.get("completion_tokens") or r.get("chunks") or 0 for r in good)
        ttft = [r["ttft_s"] for r in good if r.get("ttft_s") is not None]
        itl = [x for r in good for x in (r.get("itl_s") or [])]
        swapped = swapouts() - s0
        rows.append({
            "round": rnd, "warmup": warmup, "concurrency": level,
            "wall_s": wall, "requests": level, "ok": len(good),
            "swap_invalid": swap_invalid(swapped),
            "chunks": sum(r.get("chunks") or 0 for r in good),
            "short_requests": sum(1 for r in good
                                  if (r.get("completion_tokens") or r.get("chunks") or 0) < tokens),
            "completion_tokens": toks,
            "aggregate_tok_s": toks / wall if wall else None,
            "ttft_p50_ms": ms(percentile(ttft, 0.50)),
            "ttft_p99_ms": ms(percentile(ttft, 0.99)),
            "itl_p50_ms": ms(percentile(itl, 0.50)),
            "itl_p99_ms": ms(percentile(itl, 0.99)),
            "rss_peak_mb": (rss.take() / 1024) if rss else None,
            "swapouts": swapped,
            "requests_detail": [request_digest(r or {}) for r in res],
        })

    for level in levels:
        run_round(level, 0, True)
    for rnd in range(reps):
        start = rnd % len(levels)
        for level in levels[start:] + levels[:start]:
            run_round(level, rnd + 1, False)
    return rows


def sweep_summary(rows):
    """Median and spread over measured rounds; percentiles over every request."""
    summary = []
    levels = sorted({r["concurrency"] for r in rows if not r["warmup"]})
    for level in levels:
        rr = [r for r in rows if r["concurrency"] == level and not r["warmup"]]
        # Failed, truncated and swapped rounds are excluded the same way.
        good = [r for r in rr if r["ok"] == r["requests"] and not r["swap_invalid"]]
        agg = [r["aggregate_tok_s"] for r in good if r["aggregate_tok_s"] is not None]
        det = [q for r in good for q in r["requests_detail"] if q["ok"]]
        ttft = [q["ttft_s"] for q in det if q["ttft_s"] is not None]
        itl = [x for q in det for x in (q.get("itl_s") or [])]
        rss = [r["rss_peak_mb"] for r in rr if r["rss_peak_mb"] is not None]
        summary.append({
            "concurrency": level,
            "rounds": len(good),
            "invalid_rounds": len(rr) - len(good),
            "invalid_swap_rounds": sum(1 for r in rr if r["swap_invalid"]),
            "invalid_request_rounds": sum(1 for r in rr if r["ok"] != r["requests"]),
            "short_requests": sum(r["short_requests"] for r in good),
            "ttft_n": len(ttft),
            "itl_n": len(itl),
            "chunks_per_token": (round(sum(r["chunks"] for r in good)
                                       / sum(r["completion_tokens"] for r in good), 3)
                                 if good and sum(r["completion_tokens"] for r in good) else None),
            "aggregate_tok_s_median": round(statistics.median(agg), 3) if agg else None,
            "aggregate_tok_s_min": round(min(agg), 3) if agg else None,
            "aggregate_tok_s_max": round(max(agg), 3) if agg else None,
            "ttft_p50_ms": ms(percentile(ttft, 0.50)),
            "ttft_p99_ms": ms(percentile(ttft, 0.99)),
            "itl_p50_ms": ms(percentile(itl, 0.50)),
            "itl_p99_ms": ms(percentile(itl, 0.99)),
            "rss_peak_mb": round(max(rss), 1) if rss else None,
            "swapouts": sum(r["swapouts"] for r in rr),
            "wall_s": round(sum(r["wall_s"] for r in good), 3),
            "completion_tokens": sum(r["completion_tokens"] for r in good),
        })
    return summary


def sweep_markdown(result, model):
    sw = result["sweep"]
    lines = [
        f"# Concurrency sweep: {result['label']}",
        "",
        f"model `{model}`; {sw['tokens']} completion tokens per request; "
        f"{sw['reps']} interleaved measured rounds per level after one warmup pass; "
        f"levels {', '.join(str(x) for x in sw['levels'])}. "
        "Client-side timing on one host: one run, not a baseline. "
        "Aggregate tok/s is completion tokens divided by wall time, prefill included.",
        "",
        "| concurrency | valid rounds | aggregate tok/s (median, min..max) | "
        "TTFT p50 ms | TTFT p99 ms (n) | ITL p50 ms | ITL p99 ms (n) | chunks/token | "
        "peak RSS MB | swap-outs (pages) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    notes = []
    for s in sw["summary"]:
        agg = "-"
        if s["aggregate_tok_s_median"] is not None:
            agg = (f"{s['aggregate_tok_s_median']:.1f} "
                   f"({s['aggregate_tok_s_min']:.1f}..{s['aggregate_tok_s_max']:.1f})")
        total = s["rounds"] + s["invalid_rounds"]
        rounds = f"{s['rounds']}/{total}" + (" INVALID" if s["invalid_rounds"] else "")
        row = [str(s["concurrency"]), rounds, agg,
               number(s["ttft_p50_ms"]),
               f"{number(s['ttft_p99_ms'])} ({s['ttft_n']})",
               number(s["itl_p50_ms"]),
               f"{number(s['itl_p99_ms'])} ({s['itl_n']})",
               number(s["chunks_per_token"], 2),
               number(s["rss_peak_mb"], 0), str(s["swapouts"])]
        lines.append("| " + " | ".join(row) + " |")
        if s["invalid_rounds"]:
            notes.append(f"concurrency {s['concurrency']}: {s['invalid_rounds']} of {total} "
                         f"rounds left out ({s['invalid_request_rounds']} with a failed or "
                         f"incomplete request, {s['invalid_swap_rounds']} with more than "
                         f"{SWAP_LIMIT_BYTES >> 20} MiB of swap-outs); the row covers "
                         f"{s['rounds']} round(s) only.")
        if s["short_requests"]:
            notes.append(f"concurrency {s['concurrency']}: {s['short_requests']} request(s) "
                         f"stopped before {sw['tokens']} tokens, so levels may not be "
                         "comparable.")
        if s["chunks_per_token"] is not None and s["chunks_per_token"] < 0.95:
            notes.append(f"concurrency {s['concurrency']}: {s['chunks_per_token']:.2f} chunks "
                         "per token, so ITL is per chunk and not per token.")
    lines += ["",
              "(n) is the number of samples behind a percentile: TTFT has one per request, so "
              "its p99 is close to the maximum at small n. ITL is per streamed chunk. "
              "Peak RSS needs `--server-pid`.", ]
    lines += [f"- {n}" for n in notes]
    lines += ["",
              f"Overall: peak RSS {number(sw['rss_peak_mb'], 0)} MB, "
              f"swap-out delta {sw['swapouts_delta']} pages."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default="decode,decode_sampled,ttft,agent,concurrent,long")
    ap.add_argument("--server-pid", type=int)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--concurrency", default="1,2,4,8")
    ap.add_argument("--sweep-reps", type=int, default=5)
    ap.add_argument("--sweep-tokens", type=int, default=256)
    ap.add_argument("--nonce-seed", default=None,
                    help="derive the sweep's conversation nonces from this text, so two "
                         "servers get identical prompts (default: random per request)")
    ap.add_argument("--plan-mb", type=int,
                    default=int(os.environ.get("GUARD_PLAN_MB", "4096")),
                    help="free memory the run needs in MiB; the server already "
                         "holds the checkpoint, so this is decode headroom")
    ap.add_argument("--force", action="store_true",
                    help="start despite a busy host or low free memory; "
                         "the override is recorded in the JSON")
    a = ap.parse_args()

    levels = []
    for part in a.concurrency.split(","):
        if part.strip():
            try:
                n = int(part)
            except ValueError:
                ap.error(f"bad --concurrency level {part!r}")
            if n < 1:
                ap.error("--concurrency levels must be positive")
            if n not in levels:
                levels.append(n)
    if not levels:
        ap.error("--concurrency needs at least one level")
    if a.sweep_reps < 1:
        ap.error("--sweep-reps must be at least 1")
    if a.sweep_tokens < 1:
        ap.error("--sweep-tokens must be at least 1")

    # The server this client talks to is allowed; any other model process is
    # what the preflight is looking for.
    base = urllib.parse.urlparse(a.base_url)
    try:
        preflight = bench_guard.check(
            a.plan_mb, a.force,
            allow_pids=[a.server_pid] if a.server_pid else [],
            allow_ports=[base.port] if base.port else [],
        )
    except bench_guard.GuardRefused as exc:
        print(f"[{a.label}] guard: refusing: {exc}", file=sys.stderr)
        sys.exit(3)
    if preflight["forced"]:
        print(f"[{a.label}] guard: FORCED: {'; '.join(preflight['refusals'])}",
              file=sys.stderr)

    os.makedirs(a.out, exist_ok=True)
    watch = SwapWatch()
    watch.start()
    rss = RssPeak(a.server_pid) if a.server_pid else None
    if rss:
        rss.start()
    c = Client(a.base_url, a.model, watch)
    result = {"label": a.label, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "arms": {}}
    path = os.path.join(a.out, f"{a.label}.json")

    def save():
        result["guard"] = bench_guard.record(True, preflight, list(watch.samples))
        result["swapouts_delta"] = result["guard"]["swapouts_delta"]
        result["valid"] = ("aborted" not in result
                           and not result["guard"]["invalid"]
                           and all(arm["valid"] for arm in result["arms"].values()))
        with open(path, "w") as f:
            json.dump(result, f, indent=1)

    arms = {
        "decode": lambda: arm_decode(c, True, a.reps),
        "decode_sampled": lambda: arm_decode(c, False, a.reps),
        "decode_code": lambda: arm_decode(c, True, a.reps, CODE_TASK),
        "ttft": lambda: arm_ttft(c, [1800, 7200, 28800], 2),
        "agent": lambda: arm_agent(c, 21600, a.reps),
        "concurrent": lambda: arm_concurrent(c, 4, 2),
        "long": lambda: arm_ttft(c, [57600], 1),
        "sweep": lambda: arm_sweep(c, levels, a.sweep_reps, a.sweep_tokens, rss, a.nonce_seed),
    }
    code = 0
    try:
        for name in a.arms.split(","):
            first = bench_guard.sample()
            t0 = time.perf_counter()
            rows = arms[name]()
            wall = time.perf_counter() - t0
            last = bench_guard.sample()
            delta = 0
            if first["swapouts"] is not None and last["swapouts"] is not None:
                delta = last["swapouts"] - first["swapouts"]
            invalid, reason = bench_guard.swap_invalid(delta, last["page_size"])
            result["arms"][name] = {
                "rows": rows,
                "wall_s": wall,
                "swapouts": delta,
                "valid": not invalid,
                "invalid_reason": reason,
                "rss_peak_mb": (rss.take() / 1024) if rss else None,
            }
            if name == "sweep":
                result["sweep"] = {
                    "levels": levels,
                    "reps": a.sweep_reps,
                    "tokens": a.sweep_tokens,
                    "summary": sweep_summary(rows),
                    "rss_peak_mb": max((r["rss_peak_mb"] for r in rows
                                        if r["rss_peak_mb"] is not None), default=None),
                    "swapouts_delta": result["arms"]["sweep"]["swapouts"],
                }
                with open(os.path.join(a.out, f"{a.label}.md"), "w") as f:
                    f.write(sweep_markdown(result, a.model))
            print(f"[{a.label}] {name} done in {wall:.1f}s", flush=True)
            save()
    except Abort as e:
        result["aborted"] = str(e)
        print(f"[{a.label}] ABORT {e}", flush=True)
        code = 3
    save()
    watch.stop()
    if rss:
        rss.stop()
    sys.exit(code)


if __name__ == "__main__":
    main()
