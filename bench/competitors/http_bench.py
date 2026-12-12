#!/usr/bin/env python3
"""Engine-agnostic latency/throughput bench over the OpenAI Chat Completions API.

Every engine gets the same requests: streamed chat completions, thinking off,
a unique nonce at the start of each conversation so no prefix cache hits by
accident. Timing is client-side: TTFT is the first delta that carries text,
decode rate is (completion_tokens - 1) / (last delta - first delta).

A swap watchdog samples swap-outs (`vm_stat` on macOS, `/proc/vmstat` on Linux);
sustained swap-out aborts the run
with exit code 3 so the caller can stop the server.

The long-prompt arms (ttft, agent, long) take their context from the repo's
Rust sources at run time, so compare engines on the same checkout: a changed
tree changes the prompt text and its token count.

The sweep arm sends one prompt and one completion budget at `--concurrency`
levels (1,2,4,8 by default) for `--sweep-reps` measured rounds. Rounds are
interleaved across levels (the starting level rotates), so thermal drift and
background load hit every level equally, and each level gets one warmup pass
before the measured rounds. It reports aggregate tok/s, per-request TTFT and
inter-delta latency (ITL) as p50/p99, plus server peak RSS and swap delta, to
`<label>.json` and a Markdown table at `<label>.md`. ITL is the gap between
successive streamed text deltas, which is one token per chunk for a typical
OpenAI-compatible server. Numbers are one run on one host, not a baseline.

usage: http_bench.py --base-url http://127.0.0.1:9000/v1 --model qwen4-35b \
         --label tachyon --out DIR \
         [--arms decode,decode_sampled,decode_code,ttft,agent,concurrent,long,sweep] \
         [--concurrency 1,2,4,8] [--sweep-reps 5] [--sweep-tokens 256] \
         [--server-pid PID]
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


class SwapWatch(threading.Thread):
    """Abort when swapouts exceed `rate` pages/s for `n` consecutive samples."""

    def __init__(self, rate=2000, n=3, period=2.0):
        super().__init__(daemon=True)
        self.rate, self.n, self.period = rate, n, period
        self.tripped = None
        self.start_swapouts = swapouts()
        self._stop = threading.Event()

    def run(self):
        last, hot = swapouts(), 0
        while not self._stop.wait(self.period):
            cur = swapouts()
            r = (cur - last) / self.period
            last = cur
            hot = hot + 1 if r > self.rate else 0
            if hot >= self.n:
                self.tripped = f"swapout {r:.0f} pages/s for {self.n} samples"
                return

    def stop(self):
        self._stop.set()


def swapouts():
    if os.path.exists("/proc/vmstat"):
        with open("/proc/vmstat") as f:
            for line in f:
                if line.startswith("pswpout "):
                    return int(line.split()[1])
        return 0
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if line.startswith("Swapouts:"):
            return int(line.split()[-1].rstrip("."))
    return 0


class RssPeak(threading.Thread):
    def __init__(self, pid, period=0.5):
        super().__init__(daemon=True)
        self.pid, self.period, self.peak = pid, period, rss_kb(pid)
        self._stop = threading.Event()

    def run(self):
        while not self._stop.wait(self.period):
            self.peak = max(self.peak, rss_kb(self.pid))

    def take(self):
        p, self.peak = self.peak, rss_kb(self.pid)
        return p

    def stop(self):
        self._stop.set()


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
        buf = b""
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
        result = {
            "ok": True,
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


def nonce():
    return f"Session {uuid.uuid4().hex[:12]}."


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
            res[k] = c.chat([{"role": "system", "content": nonce()},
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


def arm_sweep(c, levels, reps, tokens, rss=None):
    """One prompt and token budget at each concurrency; rounds interleaved."""
    rows = []

    def run_round(level, rnd, warmup):
        res = [None] * level

        def go(k):
            res[k] = c.chat([{"role": "system", "content": nonce()},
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
        rows.append({
            "round": rnd, "warmup": warmup, "concurrency": level,
            "wall_s": wall, "requests": level, "ok": len(good),
            "completion_tokens": toks,
            "aggregate_tok_s": toks / wall if wall else None,
            "ttft_p50_ms": ms(percentile(ttft, 0.50)),
            "ttft_p99_ms": ms(percentile(ttft, 0.99)),
            "itl_p50_ms": ms(percentile(itl, 0.50)),
            "itl_p99_ms": ms(percentile(itl, 0.99)),
            "rss_peak_mb": (rss.take() / 1024) if rss else None,
            "swapouts": swapouts() - s0,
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
        good = [r for r in rr if r["ok"] == r["requests"]]
        agg = [r["aggregate_tok_s"] for r in good if r["aggregate_tok_s"] is not None]
        det = [q for r in good for q in r["requests_detail"] if q["ok"]]
        ttft = [q["ttft_s"] for q in det if q["ttft_s"] is not None]
        itl = [x for q in det for x in (q.get("itl_s") or [])]
        rss = [r["rss_peak_mb"] for r in rr if r["rss_peak_mb"] is not None]
        summary.append({
            "concurrency": level,
            "rounds": len(good),
            "invalid_rounds": len(rr) - len(good),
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
        "| concurrency | aggregate tok/s (median, min..max) | TTFT p50 ms | TTFT p99 ms | "
        "ITL p50 ms | ITL p99 ms | peak RSS MB | swap-outs (pages) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in sw["summary"]:
        agg = "-"
        if s["aggregate_tok_s_median"] is not None:
            agg = (f"{s['aggregate_tok_s_median']:.1f} "
                   f"({s['aggregate_tok_s_min']:.1f}..{s['aggregate_tok_s_max']:.1f})")
        row = [str(s["concurrency"]), agg,
               number(s["ttft_p50_ms"]), number(s["ttft_p99_ms"]),
               number(s["itl_p50_ms"]), number(s["itl_p99_ms"]),
               number(s["rss_peak_mb"], 0), str(s["swapouts"])]
        lines.append("| " + " | ".join(row) + " |")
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
        result["swapouts_delta"] = swapouts() - watch.start_swapouts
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
        "sweep": lambda: arm_sweep(c, levels, a.sweep_reps, a.sweep_tokens, rss),
    }
    code = 0
    try:
        for name in a.arms.split(","):
            s0 = swapouts()
            t0 = time.perf_counter()
            rows = arms[name]()
            result["arms"][name] = {
                "rows": rows,
                "wall_s": time.perf_counter() - t0,
                "swapouts": swapouts() - s0,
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
            print(f"[{a.label}] {name} done in {time.perf_counter() - t0:.1f}s", flush=True)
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
