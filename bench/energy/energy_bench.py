#!/usr/bin/env python3
"""J/token and sustained-performance measurement for a running tachyon server.

The client sends streaming chat completions; `powermetrics` samples package
power, frequency and thermal pressure every `--interval-ms` (200 by default).
Each request's decode window (first token to last token) is integrated against
those samples, so the reported J/token excludes model load and prefill.

Prefill is measured separately, after the decode phase, in both modes:
requests with a long prompt (`--prefill-tokens`, each with a different leading
word so a prefix cache cannot answer them) and one output token, whose window
(request start to first token) is integrated the same way. One prefill is
shorter than the 200 ms power sample can resolve, so they are repeated until
the windows add up to `--prefill-min-window-s`; J per prompt token is pooled
over the windows (`--prefill-tokens 0` skips it). The window includes the
request's HTTP and tokenizer time, a small share of a multi-second prefill.

`--mode sustained` repeats requests for a fixed duration and reports throughput
retention, time to settle, peak power, thermal pressure and the CPU speed limit
before/after.

A run is marked invalid (`validation.valid` false, reasons listed, exit code 3)
when the host swapped out more than 256 MiB, thermal pressure left nominal, the
CPU speed limit dropped below 100, sustained throughput fell below
`--throttle-ratio`, no repetition produced an energy window, no prefill energy
window was found, or the host was busy (another model process, GPU use with the
server idle, other processes using CPU; `host.py`). A busy host at the start
refuses the run (exit 3) unless `--allow-busy`, which records the reasons as
invalid. An interrupted
run (Ctrl-C, SIGTERM) still stops `powermetrics` and writes what it collected,
marked incomplete.

`--self-test` checks the parser and the integration math with a fixture: no
server, no model and no sudo. The exact commands and the interpretation limits
are in docs/ENERGY.md.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import platform
import random
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import host  # noqa: E402  (busy-host checks, next to this file)

SCHEMA = "tachyon-energy/1"
REPO = Path(__file__).resolve().parents[2]
# Long on purpose: the API has no way to suppress EOS, so a short answer would
# end before the 5 s energy floor and leave every rep without a result.
DEFAULT_PROMPT = (
    "Write a long, detailed essay about the history of the printing press, "
    "from woodblock printing to modern offset presses. Use many paragraphs."
)
MIN_ENERGY_WINDOW_S = 5.0
# A prefill request measures prompt processing: its window is the time to the
# first token, and the output is one token.
PREFILL_TOKENS = 4096
PREFILL_MIN_WINDOW_S = 10.0
PREFILL_MAX_REPS = 40
# Common words; the order is shuffled by a fixed generator so a prompt is the
# same text on every run and on every server.
FILLER_WORDS = (
    "river stone paper window garden copper violin harbor market silver forest "
    "engine bridge candle pillow ladder mirror anchor basket cotton dragon ember "
    "feather glacier hammer island jungle kettle lantern meadow needle orchard "
    "pebble quartz ribbon saddle timber umbrella velvet walnut yarn zephyr amber "
    "breeze cobble delta falcon granite hollow indigo juniper kernel lagoon "
    "marble nectar obsidian prairie quiver rapids summit tundra upland valley"
).split()
# CONTRIBUTING.md: a run is invalid past 256 MiB of swap-outs.
SWAP_LIMIT_BYTES = 256 * 2**20
SETTLE_TOLERANCE = 0.05
COOLDOWN_S = 2.0

_PRESSURE_RANK = {
    "nominal": 0,
    "moderate": 1,
    "heavy": 2,
    "trapping": 3,
    "sleeping": 4,
}
_ELAPSED = re.compile(r"\((\d+(?:\.\d+)?)ms elapsed\)")
_POWER = re.compile(
    r"^([A-Za-z0-9 +./_\-]*?)\s+Power(?:\s*\([^)]*\))?:\s*([0-9.]+)\s*(mW|W)\s*$"
)
_PRESSURE = re.compile(r"^Current pressure level:\s*([A-Za-z]+)\s*$")
_FREQ = re.compile(r"^(.+?)\s+frequency:\s*([0-9.]+)\s*MHz\s*$")
# powermetrics prints "GPU HW active residency:   5.78% (338 MHz: 5.8% ...)" with
# a per-frequency tail, and "GPU idle residency:  94.22%" without one. The CPU
# cores have the same pair per core, so only the GPU lines are read here.
_GPU_ACTIVE = re.compile(r"^GPU(?: HW)? active residency:\s*([0-9.]+)\s*%")
_GPU_IDLE = re.compile(r"^GPU idle residency:\s*([0-9.]+)\s*%")


def _run(argv: list[str], timeout: float = 10.0) -> str | None:
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout if proc.returncode == 0 else None


def _sysctl(name: str) -> str | None:
    out = _run(["sysctl", "-n", name])
    return out.strip() if out and out.strip() else None


def _int_or_none(value: str | None) -> int | None:
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    p = min(100.0, max(0.0, p))
    return ordered[int(round((len(ordered) - 1) * p / 100.0))]


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _git_state() -> tuple[str | None, bool | None]:
    rev = _run(["git", "-C", str(REPO), "rev-parse", "HEAD"])
    if rev is None:
        return None, None
    status = _run(["git", "-C", str(REPO), "status", "--porcelain"])
    return rev.strip(), bool(status and status.strip())


def _mlx_version() -> str | None:
    try:
        import importlib.metadata as md

        return md.version("mlx")
    except Exception:
        pass
    venv = REPO / ".venv/bin/python"
    if venv.is_file():
        out = _run(
            [str(venv), "-c", "import importlib.metadata as m; print(m.version('mlx'))"]
        )
        return out.strip() if out and out.strip() else None
    return None


def _power_source() -> str | None:
    out = _run(["pmset", "-g", "batt"])
    return out.splitlines()[0].strip() if out and out.splitlines() else None


def _swap_used_bytes() -> int | None:
    out = _sysctl("vm.swapusage")
    if out is None:
        return None
    match = re.search(r"used\s*=\s*([0-9.]+)\s*([MG])", out)
    if not match:
        return None
    value = float(match.group(1))
    return int(value * (1e9 if match.group(2) == "G" else 1e6))


def _swapouts() -> int | None:
    out = _run(["vm_stat"])
    if out is None:
        return None
    for line in out.splitlines():
        if line.startswith("Swapouts:"):
            return _int_or_none(line.split()[-1].rstrip("."))
    return None


def _speed_limit() -> int | None:
    """`pmset -g therm` CPU_Speed_Limit, when the OS recorded one."""
    out = _run(["pmset", "-g", "therm"])
    if out is None:
        return None
    match = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", out)
    return int(match.group(1)) if match else None


class PowerParser:
    """Turns `powermetrics -f text` lines into one sample per elapsed window."""

    def __init__(self) -> None:
        self.samples: list[dict] = []
        self._cur: dict | None = None

    def feed(self, line: str, now: float) -> None:
        header = _ELAPSED.search(line)
        if header:
            self._flush()
            self._cur = {
                "elapsed_s": float(header.group(1)) / 1e3,
                "t_s": now,
                "power_w": {},
                "pressure": None,
                "frequency_mhz": {},
                "gpu_active_pct": None,
            }
            return
        if self._cur is None:
            return
        line = line.strip()
        power = _POWER.match(line)
        if power:
            name = power.group(1).strip().lower()
            value = float(power.group(2))
            if power.group(3) == "mW":
                value /= 1e3
            if name == "cpu":
                self._cur["power_w"]["cpu"] = value
            elif name == "gpu":
                self._cur["power_w"]["gpu"] = value
            elif name == "ane":
                self._cur["power_w"]["ane"] = value
            elif name in ("combined", "package", "soc"):
                self._cur["power_w"][name] = value
            elif "dram" in name:
                self._cur["power_w"]["dram"] = value
            self._cur["t_s"] = now
            return
        pressure = _PRESSURE.match(line)
        if pressure:
            self._cur["pressure"] = pressure.group(1).lower()
            self._cur["t_s"] = now
            return
        freq = _FREQ.match(line)
        if freq:
            self._cur["frequency_mhz"][freq.group(1).strip().lower()] = float(freq.group(2))
            self._cur["t_s"] = now
            return
        active = _GPU_ACTIVE.match(line)
        if active:
            self._cur["gpu_active_pct"] = float(active.group(1))
            self._cur["t_s"] = now
            return
        idle = _GPU_IDLE.match(line)
        if idle and self._cur["gpu_active_pct"] is None:
            self._cur["gpu_active_pct"] = round(100.0 - float(idle.group(1)), 3)
            self._cur["t_s"] = now

    def finish(self) -> list[dict]:
        self._flush()
        return self.samples

    def _flush(self) -> None:
        cur = self._cur
        self._cur = None
        if cur is None or cur["elapsed_s"] <= 0:
            return
        powers = cur["power_w"]
        if any(name in powers for name in ("combined", "package", "soc")):
            labels = {
                "combined": "Combined Power",
                "package": "Package Power",
                "soc": "SoC Power",
            }
            for name in ("combined", "package", "soc"):
                if name in powers:
                    cur["combined_w"] = powers[name]
                    cur["combined_source"] = labels[name]
                    break
        elif all(name in powers for name in ("cpu", "gpu", "ane")):
            cur["combined_w"] = powers["cpu"] + powers["gpu"] + powers["ane"]
            cur["combined_source"] = "CPU + GPU + ANE"
        else:
            cur["combined_w"] = None
            cur["combined_source"] = None
        self.samples.append(cur)


class PowerSampler:
    """powermetrics sampler; needs `sudo -v` in the calling terminal."""

    def __init__(self, interval_ms: int = 200) -> None:
        self.interval_ms = interval_ms
        self.argv = [
            "sudo",
            "-n",
            "powermetrics",
            "--samplers",
            "cpu_power,gpu_power,thermal",
            "-f",
            "text",
            "-i",
            str(interval_ms),
            "-b",
            "1",
        ]
        self.t0 = 0.0
        self.samples: list[dict] = []
        self.raw: list[str] = []
        self.error: str | None = None
        self._parser = PowerParser()
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._stderr: tempfile.TemporaryFile | None = None
        self._lock = threading.Lock()
        self._stopped = False
        self.stop_waits = (5.0, 3.0, 3.0)  # after SIGINT, SIGTERM, SIGKILL

    def start(self) -> None:
        self.t0 = time.monotonic()
        self._stderr = tempfile.TemporaryFile(mode="w+")
        self._proc = subprocess.Popen(
            self.argv,
            stdout=subprocess.PIPE,
            stderr=self._stderr,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        time.sleep(0.2)
        if self._proc.poll() is not None:
            detail = self._tail().strip()
            raise RuntimeError(
                "powermetrics exited immediately"
                + (f": {detail}" if detail else "")
                + " (run `sudo -v` in this terminal first)"
            )
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _tail(self) -> str:
        if self._stderr is None:
            return ""
        try:
            self._stderr.flush()
            self._stderr.seek(0)
            return self._stderr.read()[-1000:]
        except Exception:
            return ""

    def _read(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            now = time.monotonic()
            with self._lock:
                self.raw.append(line.rstrip("\n"))
            self._parser.feed(line, now)

    def _signal(self, sig: int) -> None:
        # powermetrics runs as root under sudo; as a normal user only sudo itself
        # accepts the signal, and sudo relays it to its child.
        try:
            os.killpg(os.getpgid(self._proc.pid), sig)
        except (ProcessLookupError, PermissionError):
            pass

    def stop(self) -> list[dict]:
        """Stop the sampler and parse what it printed. Safe to call twice."""
        if self._stopped:
            return self.samples
        self._stopped = True
        was_running = self._proc is not None and self._proc.poll() is None
        if was_running:
            # Escalate, with a bound on every wait: a signal that is refused must
            # not leave the harness blocked after the measurement is done.
            signals = (signal.SIGINT, signal.SIGTERM, signal.SIGKILL)
            for sig, wait in zip(signals, self.stop_waits):
                self._signal(sig)
                try:
                    self._proc.wait(timeout=wait)
                    break
                except subprocess.TimeoutExpired:
                    continue
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.samples = self._parser.finish()
        detail = self._tail().strip()
        if not self.samples:
            self.error = detail or "powermetrics produced no power samples"
        elif not was_running and detail:
            self.error = f"powermetrics exited during the run: {detail}"
        return self.samples


class Client:
    """Streaming OpenAI chat client; returns the token arrival times we need."""

    def __init__(self, base_url: str, model: str, api_key: str, timeout: float) -> None:
        parsed = urllib.parse.urlparse(base_url)
        self.host = parsed.hostname
        self.port = parsed.port
        self.prefix = parsed.path.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def stream(self, prompt: str, max_tokens: int) -> dict:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You are a concise assistant."},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": 0.0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        t0 = time.monotonic()
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            conn.request(
                "POST",
                self.prefix + "/chat/completions",
                json.dumps(body),
                {
                    "content-type": "application/json",
                    "authorization": f"Bearer {self.api_key}",
                },
            )
            resp = conn.getresponse()
            if resp.status != 200:
                err = resp.read().decode("utf-8", "replace")[:400]
                return {
                    "ok": False,
                    "t_start": t0,
                    "error": f"HTTP {resp.status}: {err}",
                }
            first = last = None
            gaps: list[float] = []
            chunks = 0
            usage_tokens = None
            prompt_tokens = None
            finish = None
            text: list[str] = []
            while True:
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
                    event = json.loads(data)
                except ValueError:
                    continue
                if event.get("usage"):
                    usage_tokens = event["usage"].get("completion_tokens")
                    prompt_tokens = event["usage"].get("prompt_tokens")
                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    piece = (
                        (delta.get("content") or "")
                        + (delta.get("reasoning_content") or delta.get("reasoning") or "")
                    )
                    if piece:
                        now = time.monotonic()
                        if first is None:
                            first = now
                        else:
                            gaps.append((now - last) * 1e3)
                        last = now
                        chunks += 1
                        text.append(piece)
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
        except (OSError, http.client.HTTPException) as exc:
            return {
                "ok": False,
                "t_start": t0,
                "error": f"{type(exc).__name__}: {exc}",
            }
        finally:
            conn.close()

        if first is None or last is None:
            return {"ok": False, "t_start": t0, "error": "no content tokens"}
        tokens = usage_tokens or chunks
        window = last - first
        itl = gaps
        output = "".join(text)
        return {
            "ok": True,
            "t_start": t0,
            "ttft_s": first - t0,
            "decode_window_s": window,
            "decode_tok_s": (tokens - 1) / window if tokens > 1 and window > 0 else None,
            "chunks": chunks,
            "tokens": tokens,
            "usage_tokens": usage_tokens,
            "prompt_tokens": prompt_tokens,
            "itl_ms_p50": _percentile(itl, 50),
            "itl_ms_p95": _percentile(itl, 95),
            "itl_ms_p99": _percentile(itl, 99),
            "finish": finish,
            "output_sha256": hashlib.sha256(output.encode()).hexdigest(),
            "text_head": output[:160],
        }


def window_energy(samples: list[dict], start: float, end: float) -> tuple[float, float]:
    """Return (joules, seconds covered) for samples overlapping [start, end]."""
    if end <= start:
        return 0.0, 0.0
    joules = 0.0
    covered = 0.0
    for sample in samples:
        power = sample.get("combined_w")
        elapsed = sample.get("elapsed_s")
        if power is None or not elapsed:
            continue
        lo = sample["t_s"] - elapsed
        hi = sample["t_s"]
        overlap = min(end, hi) - max(start, lo)
        if overlap > 0:
            joules += power * overlap
            covered += overlap
    return joules, covered


def attach_energy(
    req: dict, samples: list[dict], min_window: float = MIN_ENERGY_WINDOW_S
) -> None:
    req["decode_energy_j"] = None
    req["j_per_token"] = None
    req["energy_reason"] = None
    if not req.get("ok"):
        req["energy_reason"] = "request failed"
        return
    if req.get("window_s", 0) < min_window:
        req["energy_reason"] = f"decode window < {min_window:g} s"
        if req.get("finish") == "stop":
            req["energy_reason"] += (
                f" (the model stopped by itself after {req.get('tokens')} tokens;"
                " use a prompt that asks for a longer answer)"
            )
        return
    if not req.get("tokens"):
        req["energy_reason"] = "no generated tokens"
        return
    joules, covered = window_energy(samples, req["_first"], req["_last"])
    if joules <= 0:
        req["energy_reason"] = "no power samples in the decode window"
        return
    if covered < 0.8 * req["window_s"]:
        req["energy_reason"] = (
            f"power samples cover {covered:.2f} s of a {req['window_s']:.2f} s window"
        )
        return
    req["decode_energy_j"] = joules
    req["j_per_token"] = joules / req["tokens"]


def build_prefill_prompt(words: int, index: int) -> str:
    """A prompt of about `words` words: fixed filler text, led by a per-request word."""
    rnd = random.Random(0x7AC4)
    body = [FILLER_WORDS[rnd.randrange(len(FILLER_WORDS))] for _ in range(max(1, words))]
    return (
        f"Request {index:03d}. Read the following notes and say only OK.\n"
        + " ".join(body)
    )


def attach_prefill_energy(req: dict, samples: list[dict]) -> None:
    """Energy of the prefill window [request start, first token] of one request."""
    req["prefill_energy_j"] = None
    req["prefill_reason"] = None
    if not req.get("ok"):
        req["prefill_reason"] = "request failed"
        return
    window = req.get("ttft_s") or 0.0
    if not req.get("prompt_tokens"):
        req["prefill_reason"] = "the server did not report prompt tokens"
        return
    joules, covered = window_energy(samples, req["t_start"], req["t_start"] + window)
    if joules <= 0:
        req["prefill_reason"] = "no power samples in the prefill window"
    elif covered < 0.8 * window:
        req["prefill_reason"] = f"power samples cover {covered:.2f} s of a {window:.2f} s window"
    else:
        req["prefill_energy_j"] = joules


def prefill_summary(reqs: list[dict], min_window_s: float) -> dict:
    """Pooled J per prompt token over the prefill windows that have energy."""
    good = [r for r in reqs if r.get("prefill_energy_j") is not None]
    window = sum(r["ttft_s"] for r in good)
    tokens = sum(r["prompt_tokens"] for r in good)
    joules = sum(r["prefill_energy_j"] for r in good)
    valid = bool(good) and window >= min_window_s and tokens > 0
    reasons = sorted({r["prefill_reason"] for r in reqs if r.get("prefill_reason")})
    if good and window < min_window_s:
        reasons.append(f"prefill windows add up to {window:.1f} s, below {min_window_s:g} s")
    rates = [r["prompt_tokens"] / r["ttft_s"] for r in good if r.get("ttft_s")]
    return {
        "requests": len(reqs),
        "requests_with_energy": len(good),
        "prompt_tokens": tokens,
        "window_s": window,
        "prefill_tok_s": _median(rates),
        "j_per_prompt_token": joules / tokens if valid else None,
        "j_per_1k_prompt_tokens": joules / tokens * 1e3 if valid else None,
        "valid": valid,
        "notes": reasons,
    }


def run_prefill(client: "Client", target_tokens: int, min_window_s: float,
                max_reps: int = PREFILL_MAX_REPS) -> list[dict]:
    """Long-prompt, one-token requests until their time to first token adds up.

    The first request sizes the prompt: the server's own prompt token count
    scales the word count to the target. Failed requests end the phase.
    """
    words = max(1, int(target_tokens / 1.3))
    reqs: list[dict] = []
    total = 0.0
    for index in range(max_reps):
        req = client.stream(build_prefill_prompt(words, index), 1)
        req["phase"] = "prefill"
        req["_start"] = req.get("t_start")
        if not req.get("ok"):
            reqs.append(req)
            break
        if index == 0 and req.get("prompt_tokens"):
            # Rescale once; this request stays in the pool with its own count.
            scale = target_tokens / max(1, req["prompt_tokens"])
            words = max(1, int(words * scale))
        reqs.append(req)
        total += req.get("ttft_s") or 0.0
        if total >= min_window_s:
            break
    return reqs


def build_buckets(
    reps: list[dict], measure_start: float, bucket_s: float, samples: list[dict]
) -> list[dict]:
    buckets: dict[int, list[dict]] = {}
    for rep in reps:
        if rep.get("phase") != "measured":
            continue
        index = max(0, int((rep["_start"] - measure_start) // bucket_s))
        buckets.setdefault(index, []).append(rep)
    out: list[dict] = []
    for index in sorted(buckets):
        group = buckets[index]
        ok = [r for r in group if r.get("ok")]
        tokens = sum(r["tokens"] for r in ok)
        window = sum(r["decode_window_s"] for r in ok)
        energy = sum(r["decode_energy_j"] or 0.0 for r in ok)
        energy_tokens = sum(r["tokens"] for r in ok if r["decode_energy_j"] is not None)
        lo = measure_start + index * bucket_s
        hi = lo + bucket_s
        watts, covered = window_energy(samples, lo, hi)
        pressures = [s for s in samples if lo <= s["t_s"] <= hi]
        out.append(
            {
                "bucket": index,
                "t_s": round(lo - measure_start, 3),
                "requests": len(group),
                "tokens": tokens,
                "decode_tok_s": tokens / window if window > 0 else None,
                "j_per_token": energy / energy_tokens if energy_tokens else None,
                "combined_w_mean": watts / covered if covered > 0 else None,
                "pressure": max(
                    (s.get("pressure") for s in pressures if s.get("pressure")),
                    key=lambda p: _PRESSURE_RANK.get(p, -1),
                    default=None,
                ),
            }
        )
    return out


def _retention(buckets: list[dict]) -> tuple[float | None, float | None, float | None]:
    rates = [b["decode_tok_s"] for b in buckets if b["decode_tok_s"] is not None]
    if len(rates) < 4:
        return None, None, None
    edge = max(1, len(rates) // 4)
    head = _median(rates[:edge])
    tail = _median(rates[-edge:])
    if head is None or tail is None or head <= 0:
        return None, head, tail
    return tail / head * 100.0, head, tail


def settle_time(buckets: list[dict], tolerance: float = SETTLE_TOLERANCE) -> float | None:
    """Start of the first bucket after which throughput stays within `tolerance`
    of its final level (median of the last quarter), in seconds from the start
    of the measured phase. None when there is too little data to say."""
    rates = [(b["t_s"], b["decode_tok_s"]) for b in buckets if b["decode_tok_s"] is not None]
    if len(rates) < 4:
        return None
    edge = max(1, len(rates) // 4)
    final = _median([r for _, r in rates[-edge:]])
    if not final or final <= 0:
        return None
    settled = None
    for t, rate in reversed(rates):
        if abs(rate - final) / final > tolerance:
            break
        settled = t
    return settled


def run_validity(
    *,
    swapouts_delta: int | None,
    page_bytes: int,
    thermal_max: str | None,
    speed_before: int | None,
    speed_after: int | None,
    extra: list[str] | None = None,
) -> list[str]:
    """Reasons a run must not be averaged into a result; empty when it may be."""
    reasons: list[str] = []
    if swapouts_delta is None:
        reasons.append("swap-outs could not be read, so a quiet host is not shown")
    elif swapouts_delta * page_bytes > SWAP_LIMIT_BYTES:
        reasons.append(
            f"{swapouts_delta * page_bytes / 2**20:.0f} MiB swapped out during the run "
            f"(limit {SWAP_LIMIT_BYTES // 2**20} MiB)"
        )
    if thermal_max is None:
        reasons.append("thermal pressure was not reported")
    elif _PRESSURE_RANK.get(thermal_max, 1) > 0:
        reasons.append(f"thermal pressure reached {thermal_max}")
    for when, limit in (("before", speed_before), ("after", speed_after)):
        if limit is not None and limit < 100:
            reasons.append(f"CPU_Speed_Limit {limit} {when} the run")
    return reasons + list(extra or [])


def redact_argv(argv: list[str]) -> list[str]:
    """argv for the report without the value of --api-key."""
    out: list[str] = []
    hide = False
    for arg in argv:
        if hide:
            out.append("REDACTED")
            hide = False
        elif arg == "--api-key":
            out.append(arg)
            hide = True
        elif arg.startswith("--api-key="):
            out.append("--api-key=REDACTED")
        else:
            out.append(arg)
    return out


def _public_rep(rep: dict, t0: float) -> dict:
    out = {key: value for key, value in rep.items() if not key.startswith("_")}
    out["t_s"] = round(rep["_start"] - t0, 3)
    out.pop("t_start", None)
    return out


def _public_sample(sample: dict, t0: float) -> dict:
    out = dict(sample)
    out["t_s"] = round(sample["t_s"] - t0, 3)
    return out


def self_test() -> None:
    fixture = """\
*** Sampled system activity (fixture start) (1000.00ms elapsed) ***

**** CPU Power ****
E-Cluster Power: 100 mW
P0-Cluster Power: 2000 mW
CPU Power: 2100 mW
GPU Power: 400 mW
ANE Power: 0 mW
DRAM Power: 500 mW
Combined Power (CPU + GPU + ANE): 2500 mW

**** Thermal pressure ****
Current pressure level: Nominal

*** Sampled system activity (fixture end) (1000.00ms elapsed) ***

**** CPU Power ****
CPU Power: 2600 mW
GPU Power: 400 mW
ANE Power: 0 mW
Combined Power (CPU + GPU + ANE): 3000 mW

**** Thermal pressure ****
Current pressure level: Moderate
"""
    parser = PowerParser()
    lines = fixture.splitlines()
    split = next(i for i, line in enumerate(lines) if i > 0 and "ms elapsed" in line)
    # Feed the two samples with the clock at the end of each window.
    for line in lines[:split]:
        parser.feed(line, 1.0)
    for line in lines[split:]:
        parser.feed(line, 2.0)
    parser.finish()
    assert len(parser.samples) == 2, parser.samples
    first, second = parser.samples
    assert abs(first["combined_w"] - 2.5) < 1e-9, first
    assert abs(second["combined_w"] - 3.0) < 1e-9, second
    assert first["combined_source"] == "Combined Power", first
    assert first["pressure"] == "nominal", first
    assert second["pressure"] == "moderate", second
    assert abs(first["elapsed_s"] - 1.0) < 1e-9, first

    joules, covered = window_energy(parser.samples, 0.5, 1.5)
    assert abs(joules - 2.75) < 1e-9, joules
    assert abs(covered - 1.0) < 1e-9, covered

    req = {
        "ok": True,
        "window_s": 1.0,
        "tokens": 100,
        "_first": 0.5,
        "_last": 1.5,
    }
    attach_energy(req, parser.samples)
    assert req["j_per_token"] is None and "decode window" in req["energy_reason"], req

    req["window_s"] = 5.0
    req["_first"] = 0.5
    req["_last"] = 5.5
    attach_energy(req, parser.samples)
    assert req["j_per_token"] is None and "cover" in req["energy_reason"], req

    # Extend the fixture to a 5 s window and check the integrated energy.
    extended = []
    for i in range(5):
        extended.append(
            {
                "t_s": float(i + 1),
                "elapsed_s": 1.0,
                "combined_w": 2.0,
                "pressure": "nominal",
            }
        )
    req2 = {"ok": True, "window_s": 5.0, "tokens": 100, "_first": 0.0, "_last": 5.0}
    attach_energy(req2, extended)
    assert abs(req2["decode_energy_j"] - 10.0) < 1e-9, req2
    assert abs(req2["j_per_token"] - 0.1) < 1e-9, req2

    buckets = build_buckets(
        [
            {
                "phase": "measured",
                "_start": 0.0,
                "ok": True,
                "tokens": 100,
                "decode_window_s": 1.0,
                "decode_energy_j": 10.0,
            },
            {
                "phase": "measured",
                "_start": 10.0,
                "ok": True,
                "tokens": 100,
                "decode_window_s": 2.0,
                "decode_energy_j": 10.0,
            },
        ],
        0.0,
        10.0,
        extended,
    )
    assert len(buckets) == 2, buckets
    assert buckets[0]["decode_tok_s"] == 100.0, buckets
    assert buckets[1]["decode_tok_s"] == 50.0, buckets

    retention, head, tail = _retention(buckets * 2)
    assert retention == 50.0 and head == 100.0 and tail == 50.0, (retention, head, tail)

    public = _public_rep(
        {"ok": True, "t_start": 10.0, "_start": 10.0, "window_s": 1.0}, 9.0
    )
    assert public["t_s"] == 1.0 and "t_start" not in public, public

    _self_test_edges()
    print(
        "self-test: ok (parser, energy integration, edge error, validity, settle, "
        "redaction, sampler shutdown)"
    )


def _step_trace(interval_s: float, total_s: float, decode: tuple[float, float]) -> list[dict]:
    """Samples of a 30 W decode burst on a 10 W idle floor, one value per interval:
    each sample reports the average power over its own interval, as powermetrics does."""
    lo, hi = decode
    samples = []
    n = int(round(total_s / interval_s))
    for i in range(n):
        a, b = i * interval_s, (i + 1) * interval_s
        busy = max(0.0, min(b, hi) - max(a, lo))
        samples.append(
            {
                "t_s": b,
                "elapsed_s": interval_s,
                "combined_w": (10.0 * (interval_s - busy) + 30.0 * busy) / interval_s,
                "pressure": "nominal",
            }
        )
    return samples


def _self_test_edges() -> None:
    # Partial edge samples count in proportion to their overlap: a window
    # covering a quarter of a 4 W sample and all of a 2 W sample.
    two = [
        {"t_s": 1.0, "elapsed_s": 1.0, "combined_w": 4.0},
        {"t_s": 2.0, "elapsed_s": 1.0, "combined_w": 2.0},
    ]
    joules, covered = window_energy(two, 0.75, 2.0)
    assert abs(joules - (4.0 * 0.25 + 2.0)) < 1e-9 and abs(covered - 1.25) < 1e-9, (joules, covered)

    # A decode burst that starts and ends mid-sample: 5.3 s at 30 W = 159 J.
    truth = 30.0 * 5.3
    errors = {}
    for interval in (1.0, 0.2):
        samples = _step_trace(interval, 12.0, (3.4, 8.7))
        joules, covered = window_energy(samples, 3.4, 8.7)
        assert abs(covered - 5.3) < 1e-9, covered
        errors[interval] = (joules - truth) / truth
    # At 1 Hz the two edge samples average decode with idle and under-count by
    # about 8%; at 200 ms the bound is a fifth of that.
    assert -0.12 < errors[1.0] < -0.05, errors
    assert abs(errors[0.2]) < 0.02, errors

    # powermetrics prints the active line with a per-frequency tail and the idle
    # line without one; the stored value must be the GPU active percentage.
    parser = PowerParser()
    for line in (
        "*** Sampled system activity (t) (200.00ms elapsed) ***",
        "CPU 0 idle residency:  87.95%",
        "GPU HW active frequency: 338 MHz",
        "GPU HW active residency:   5.78% (338 MHz: 5.8% 618 MHz:   0%)",
        "GPU idle residency:  94.22%",
        "GPU Power: 53 mW",
    ):
        parser.feed(line, 1.0)
    parser.finish()
    assert parser.samples[0]["gpu_active_pct"] == 5.78, parser.samples[0]
    parser = PowerParser()
    for line in ("*** x (200.00ms elapsed) ***", "GPU idle residency:  94.22%"):
        parser.feed(line, 1.0)
    parser.finish()
    assert abs(parser.samples[0]["gpu_active_pct"] - 5.78) < 1e-9, parser.samples[0]

    # A model that stops early is named, not just reported as a short window.
    req = {"ok": True, "window_s": 2.0, "tokens": 120, "finish": "stop", "_first": 0, "_last": 2}
    attach_energy(req, [])
    assert "stopped by itself after 120 tokens" in req["energy_reason"], req

    # Validity: swap past the limit, pressure above nominal, a lowered speed limit.
    page = 16384
    quiet = dict(page_bytes=page, thermal_max="nominal", speed_before=100, speed_after=100)
    assert run_validity(swapouts_delta=0, **quiet) == []
    assert run_validity(swapouts_delta=SWAP_LIMIT_BYTES // page, **quiet) == []
    over = run_validity(swapouts_delta=SWAP_LIMIT_BYTES // page + 1, **quiet)
    assert len(over) == 1 and "swapped out" in over[0], over
    hot = run_validity(swapouts_delta=0, **{**quiet, "thermal_max": "moderate"})
    assert hot == ["thermal pressure reached moderate"], hot
    slow = run_validity(swapouts_delta=0, **{**quiet, "speed_after": 80})
    assert slow == ["CPU_Speed_Limit 80 after the run"], slow
    assert run_validity(swapouts_delta=None, **quiet)
    assert run_validity(swapouts_delta=0, **{**quiet, "thermal_max": None})
    assert run_validity(swapouts_delta=0, extra=["x"], **quiet) == ["x"]

    # Settle time: slow ramp, then flat within 5% of the final level.
    def buckets_of(rates):
        return [{"t_s": 10.0 * i, "decode_tok_s": r} for i, r in enumerate(rates)]

    assert settle_time(buckets_of([50, 70, 90, 100, 101, 99, 100, 100])) == 30.0
    assert settle_time(buckets_of([100, 100, 100, 100, 100, 100, 100, 100])) == 0.0
    assert settle_time(buckets_of([100, 90, 100])) is None
    # A dip below the tolerance after reaching the level resets the settle time.
    assert settle_time(buckets_of([100, 100, 80, 100, 100, 100, 100, 100])) == 30.0

    assert redact_argv(["x.py", "--api-key", "sk-secret", "--label", "a"]) == [
        "x.py", "--api-key", "REDACTED", "--label", "a"]
    assert redact_argv(["--api-key=sk-secret"]) == ["--api-key=REDACTED"]

    # Shutdown without sudo or powermetrics: a child that ignores SIGINT and
    # SIGTERM is killed within the bounded waits, and a second stop() is a no-op.
    child = (
        "import signal, sys, time\n"
        "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "print('*** s (200.00ms elapsed) ***', flush=True)\n"
        "print('Combined Power (CPU + GPU + ANE): 1000 mW', flush=True)\n"
        "print('*** s (200.00ms elapsed) ***', flush=True)\n"
        "time.sleep(60)\n"
    )
    sampler = PowerSampler()
    sampler.argv = [sys.executable, "-c", child]
    sampler.stop_waits = (0.3, 0.3, 3.0)
    sampler.start()
    time.sleep(0.5)
    begun = time.monotonic()
    samples = sampler.stop()
    assert time.monotonic() - begun < 5.0
    assert sampler._proc.poll() is not None
    assert abs(samples[0]["combined_w"] - 1.0) < 1e-9, samples
    assert sampler.stop() is samples


def _env_block(args: argparse.Namespace) -> dict:
    rev, dirty = _git_state()
    mem = _sysctl("hw.memsize")
    os_version = _run(["sw_vers", "-productVersion"])
    return {
        "machine": _sysctl("hw.model"),
        "chip": _sysctl("machdep.cpu.brand_string"),
        "arch": platform.machine(),
        "os": (os_version or "").strip() or None,
        "ram_gib": round(int(mem) / 2**30, 1) if mem and mem.isdigit() else None,
        "python": platform.python_version(),
        "git_rev": rev,
        "git_dirty": dirty,
        "rustc": (_run(["rustc", "--version"]) or "").strip() or None,
        "mlx_version": _mlx_version(),
        "power_source": _power_source(),
        "model_sha256": args.model_sha256,
        "quant": args.quant,
        "build_profile": args.build_profile,
        "spec_mode": args.spec_mode,
    }


def _print_summary(label: str, env: dict, workload: dict, summary: dict, paths: list[Path]) -> None:
    print(f"series: {label}")
    print(
        f"machine: {env.get('chip') or 'unknown'} / {env.get('machine') or 'unknown'}, "
        f"{env.get('os') or 'unknown'}, {env.get('power_source') or 'unknown'}"
    )
    print(
        f"workload: {workload['mode']}, {workload['max_tokens']} max tokens, "
        f"temperature 0, prompt sha256 {workload['prompt_sha256']}"
    )
    for key in ("decode_tok_s", "j_per_token", "j_per_1k_tokens", "retention_pct"):
        if summary.get(key) is not None:
            print(f"{key}: {summary[key]:.4f}")
    prefill = summary.get("prefill")
    if prefill and prefill.get("j_per_prompt_token") is not None:
        print(
            f"j_per_prompt_token: {prefill['j_per_prompt_token']:.5f} "
            f"({prefill['prompt_tokens']} prompt tokens, {prefill['window_s']:.1f} s of prefill)"
        )
    if summary.get("throttle_reasons"):
        print("throttle: " + ", ".join(summary["throttle_reasons"]))
    if summary.get("settle_s") is not None:
        print(f"settle_s: {summary['settle_s']:.1f}")
    print(f"valid: {summary.get('valid')}")
    for path in paths:
        print(f"artifact: {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", default="http://127.0.0.1:9000/v1")
    ap.add_argument("--model", default="qwen4-35b")
    ap.add_argument("--api-key", default="local")
    ap.add_argument("--label", default="qwen4")
    ap.add_argument("--out", default="runs/energy")
    ap.add_argument("--mode", choices=("energy", "sustained"), default="energy")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--cooldown", type=float, default=COOLDOWN_S)
    ap.add_argument("--duration", type=float, default=600.0)
    ap.add_argument("--warmup-s", type=float, default=30.0)
    ap.add_argument("--bucket-s", type=float, default=10.0)
    ap.add_argument("--throttle-ratio", type=float, default=0.90)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument(
        "--interval-ms",
        type=int,
        default=200,
        help="powermetrics sample interval; the first and last sample of a decode "
        "window are shared with the idle time around it, so shorter is more exact",
    )
    ap.add_argument("--prefill-tokens", type=int, default=PREFILL_TOKENS,
                    help="prompt length of the prefill phase; 0 skips it")
    ap.add_argument("--prefill-min-window-s", type=float, default=PREFILL_MIN_WINDOW_S)
    ap.add_argument("--max-foreign-cpu", type=float, default=host.FOREIGN_CPU_MAX_PCT,
                    help="other processes' CPU (percent of one core) above which the "
                    "host is busy")
    ap.add_argument("--allow-busy", action="store_true",
                    help="run on a busy host anyway; the run is recorded as invalid")
    ap.add_argument("--no-host-check", action="store_true",
                    help="skip the busy-host checks; the run is recorded as invalid")
    ap.add_argument("--model-sha256", default=None)
    ap.add_argument("--quant", default="unknown")
    ap.add_argument("--build-profile", default="unknown")
    ap.add_argument("--spec-mode", default="unknown")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return 0

    if args.max_tokens < 1 or args.reps < 1 or args.interval_ms < 1:
        ap.error("--max-tokens, --reps and --interval-ms must be positive")
    if args.mode == "sustained" and args.duration <= 0:
        ap.error("--duration must be positive")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    safe_label = re.sub(r"[^A-Za-z0-9_.-]", "_", args.label)
    env = _env_block(args)
    prompt_sha = hashlib.sha256(args.prompt.encode()).hexdigest()
    workload = {
        "mode": args.mode,
        "prompt": args.prompt,
        "prompt_sha256": prompt_sha,
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
        "reps": args.reps if args.mode == "energy" else None,
        "warmup": args.warmup if args.mode == "energy" else None,
        "duration_s": args.duration if args.mode == "sustained" else None,
        "warmup_s": args.warmup_s if args.mode == "sustained" else None,
        "bucket_s": args.bucket_s if args.mode == "sustained" else None,
        "cooldown_s": args.cooldown if args.mode == "energy" else None,
        "prefill_tokens": args.prefill_tokens,
        "prefill_min_window_s": args.prefill_min_window_s,
    }
    watch = None
    host_reasons: list[str] = []
    if not args.no_host_check:
        watch = host.HostWatch(args.base_url, max_foreign_cpu=args.max_foreign_cpu)
        host_reasons = watch.preflight()
        if host_reasons and not args.allow_busy:
            print("energy: the host is busy, nothing was measured:", file=sys.stderr)
            for reason in host_reasons:
                print(f"  - {reason}", file=sys.stderr)
            print("energy: stop the other load, or --allow-busy to record an invalid run",
                  file=sys.stderr)
            return 3
    swap_before = _swap_used_bytes()
    swapouts_before = _swapouts()
    speed_before = _speed_limit()
    sampler = PowerSampler(args.interval_ms)

    def _terminate(signum, frame):  # noqa: ARG001
        raise KeyboardInterrupt(signal.Signals(signum).name)

    signal.signal(signal.SIGTERM, _terminate)
    try:
        sampler.start()
    except RuntimeError as exc:
        print(f"energy: {exc}", file=sys.stderr)
        return 2

    client = Client(args.base_url, args.model, args.api_key, args.timeout)
    if watch is not None:
        watch.start()
    reps: list[dict] = []
    prefill_reps: list[dict] = []
    measure_start = measure_end = None
    interrupted: str | None = None
    try:
        warm = client.stream(args.prompt, 8)
        if not warm["ok"]:
            raise RuntimeError(f"warmup failed: {warm.get('error')}")
        if args.mode == "energy":
            for _ in range(max(0, args.warmup - 1)):
                client.stream(args.prompt, 8)
            for index in range(args.reps):
                rep = client.stream(args.prompt, args.max_tokens)
                rep["rep"] = index + 1
                rep["phase"] = "measured"
                rep["_start"] = rep["t_start"]
                reps.append(rep)
                if index + 1 < args.reps:
                    time.sleep(args.cooldown)
        else:
            deadline = time.monotonic() + max(0.0, args.warmup_s)
            while time.monotonic() < deadline:
                client.stream(args.prompt, args.max_tokens)
            measure_start = time.monotonic()
            deadline = measure_start + args.duration
            while time.monotonic() < deadline:
                rep = client.stream(args.prompt, args.max_tokens)
                rep["phase"] = "measured"
                rep["_start"] = rep["t_start"]
                reps.append(rep)
                if not rep["ok"]:
                    print(f"energy: request failed: {rep['error']}", file=sys.stderr)
            measure_end = time.monotonic()
        if args.prefill_tokens > 0:
            if args.mode == "energy":
                time.sleep(args.cooldown)
            prefill_reps = run_prefill(
                client, args.prefill_tokens, args.prefill_min_window_s
            )
    except RuntimeError as exc:
        print(f"energy: {exc}", file=sys.stderr)
        sampler.stop()
        if watch is not None:
            watch.stop()
        return 2
    except BaseException as exc:  # Ctrl-C, SIGTERM or a bug: keep what was measured
        interrupted = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
        print(f"energy: interrupted ({interrupted}); writing partial results", file=sys.stderr)
    if measure_start is not None and measure_end is None:
        measure_end = time.monotonic()

    try:
        # Let the sampler close its last window before stopping.
        time.sleep(min(1.5, max(0.5, args.interval_ms / 1000.0 * 1.5)))
    except KeyboardInterrupt:
        interrupted = interrupted or "KeyboardInterrupt"
    finally:
        samples = sampler.stop()
    if not samples:
        print(f"energy: {sampler.error or 'no power samples'}", file=sys.stderr)
        return 2

    for rep in reps:
        rep["window_s"] = rep.get("decode_window_s") or 0.0
        rep["_first"] = (
            rep["t_start"] + rep["ttft_s"] if rep.get("ok") and rep.get("ttft_s") is not None else 0.0
        )
        rep["_last"] = rep["_first"] + rep["window_s"]
        attach_energy(
            rep,
            samples,
            min_window=0.0 if args.mode == "sustained" else MIN_ENERGY_WINDOW_S,
        )

    for rep_ in prefill_reps:
        attach_prefill_energy(rep_, samples)
    prefill = prefill_summary(prefill_reps, args.prefill_min_window_s)
    if watch is not None:
        host_reasons = list(host_reasons)
        host_reasons += [r for r in watch.stop() if r not in host_reasons]
    swap_after = _swap_used_bytes()
    swapouts_after = _swapouts()
    speed_after = _speed_limit()

    pressures = [str(s.get("pressure") or "").lower() for s in samples if s.get("pressure")]
    thermal_max = max(pressures, key=lambda p: _PRESSURE_RANK.get(p, -1), default=None)
    power_values = [s["combined_w"] for s in samples if s.get("combined_w") is not None]
    peak_w = max(power_values) if power_values else None
    thermal_events = sum(1 for p in pressures if _PRESSURE_RANK.get(p, -1) >= 2)

    if args.mode == "energy":
        valid = [r for r in reps if r["j_per_token"] is not None]
        jpt = _median([r["j_per_token"] for r in valid])
        rates = [r["decode_tok_s"] for r in reps if r.get("decode_tok_s") is not None]
        summary = {
            "reps": len(reps),
            "valid_reps": len(valid),
            "decode_tok_s": _median(rates),
            "j_per_token": jpt,
            "j_per_token_min": min((r["j_per_token"] for r in valid), default=None),
            "j_per_token_max": max((r["j_per_token"] for r in valid), default=None),
            "j_per_1k_tokens": jpt * 1e3 if jpt is not None else None,
            "decode_window_s": _median(
                [r["window_s"] for r in reps if r.get("window_s", 0) > 0]
            ),
            "ttft_s": _median([r["ttft_s"] for r in reps if r.get("ttft_s") is not None]),
            "itl_ms_p50": _median(
                [r["itl_ms_p50"] for r in reps if r.get("itl_ms_p50") is not None]
            ),
            "itl_ms_p99": _median(
                [r["itl_ms_p99"] for r in reps if r.get("itl_ms_p99") is not None]
            ),
            "combined_w_peak": peak_w,
            "thermal_pressure_max": thermal_max,
            "thermal_events": thermal_events,
            "cpu_speed_limit_before": speed_before,
            "cpu_speed_limit_after": speed_after,
            "swapouts_delta": (
                swapouts_after - swapouts_before
                if swapouts_after is not None and swapouts_before is not None
                else None
            ),
            "swap_used_mib_after": round(swap_after / 2**20, 1) if swap_after is not None else None,
            "notes": sorted({r["energy_reason"] for r in reps if r.get("energy_reason")}),
        }
        buckets = []
    else:
        measured = [r for r in reps if r.get("phase") == "measured"]
        buckets = build_buckets(measured, measure_start or 0.0, args.bucket_s, samples)
        total_tokens = sum(r["tokens"] for r in measured if r.get("ok"))
        total_window = sum(
            r["decode_window_s"] for r in measured if r.get("ok") and r.get("decode_window_s")
        )
        total_joules = sum(r["decode_energy_j"] or 0.0 for r in measured)
        energy_tokens = sum(
            r["tokens"] for r in measured if r.get("ok") and r["decode_energy_j"] is not None
        )
        energy_window = sum(
            r["window_s"]
            for r in measured
            if r.get("ok") and r["decode_energy_j"] is not None
        )
        energy_valid = energy_tokens > 0 and energy_window >= MIN_ENERGY_WINDOW_S
        retention, first_rate, last_rate = _retention(buckets)
        reasons: list[str] = []
        if retention is not None and retention < args.throttle_ratio * 100.0:
            reasons.append(f"throughput retention {retention:.1f}%")
        if thermal_events:
            reasons.append(f"{thermal_events} thermal-pressure sample(s) at heavy or above")
        if speed_after is not None and speed_after < 100:
            reasons.append(f"CPU_Speed_Limit {speed_after} after the run")
        summary = {
            "duration_s": round((measure_end or 0.0) - (measure_start or 0.0), 3),
            "requests": len(measured),
            "tokens": total_tokens,
            "decode_tok_s": total_tokens / total_window if total_window > 0 else None,
            "settle_s": settle_time(buckets),
            "decode_tok_s_first_quarter": first_rate,
            "decode_tok_s_last_quarter": last_rate,
            "retention_pct": retention,
            "j_per_token": total_joules / energy_tokens if energy_valid else None,
            "j_per_1k_tokens": (total_joules / energy_tokens * 1e3) if energy_valid else None,
            "energy_window_s": energy_window,
            "throttled": bool(reasons),
            "throttle_reasons": reasons,
            "combined_w_peak": peak_w,
            "thermal_pressure_max": thermal_max,
            "thermal_events": thermal_events,
            "cpu_speed_limit_before": speed_before,
            "cpu_speed_limit_after": speed_after,
            "swapouts_delta": (
                swapouts_after - swapouts_before
                if swapouts_after is not None and swapouts_before is not None
                else None
            ),
            "swap_used_mib_after": round(swap_after / 2**20, 1) if swap_after is not None else None,
            "notes": sorted({r["energy_reason"] for r in measured if r.get("energy_reason")}),
        }

    extra: list[str] = []
    if interrupted:
        extra.append(f"run interrupted ({interrupted}); results are partial")
    if args.mode == "energy":
        if summary["valid_reps"] == 0:
            extra.append(
                "no repetition produced an energy window: "
                + ("; ".join(summary["notes"]) or "no repetitions finished")
            )
    else:
        extra += summary["throttle_reasons"]
        if summary["j_per_token"] is None:
            extra.append("no energy window of at least "
                         f"{MIN_ENERGY_WINDOW_S:g} s in the measured phase")
    if args.prefill_tokens > 0 and not interrupted:
        if not prefill["valid"]:
            extra.append("no prefill energy window of at least "
                         f"{args.prefill_min_window_s:g} s"
                         + (f" ({'; '.join(prefill['notes'])})" if prefill["notes"] else ""))
    summary["prefill"] = prefill if args.prefill_tokens > 0 else None
    if watch is None:
        extra.append("busy-host checks skipped (--no-host-check)")
    extra += [f"busy host: {r}" for r in host_reasons]
    swapouts_delta = summary["swapouts_delta"]
    invalid_reasons = run_validity(
        swapouts_delta=swapouts_delta,
        page_bytes=os.sysconf("SC_PAGE_SIZE"),
        thermal_max=thermal_max,
        speed_before=speed_before,
        speed_after=speed_after,
        extra=extra,
    )
    summary["valid"] = not invalid_reasons

    report = {
        "schema": SCHEMA,
        "started": datetime.now(timezone.utc).isoformat(),
        "command": {"argv": redact_argv(sys.argv), "sampler": " ".join(sampler.argv)},
        "env": env,
        "workload": workload,
        "mode": args.mode,
        "summary": summary,
        "reps": [_public_rep(rep, sampler.t0) for rep in reps],
        "prefill_reps": [_public_rep(rep, sampler.t0) for rep in prefill_reps],
        "buckets": buckets,
        "validation": {
            "gate": False,
            "gate_reason": "this harness measures energy and sustained power only; "
            "the full claim checklist is CONTRIBUTING.md, Performance claims",
            "power_samples": len(samples),
            "valid": not invalid_reasons,
            "invalid_reasons": invalid_reasons,
            "complete": interrupted is None,
            "interrupted": interrupted,
            # No swap-outs past the limit during the run; swap in use before it is
            # recorded below but is normal on a Mac that has ever been busy.
            "quiet_host": swapouts_delta is not None
            and swapouts_delta * os.sysconf("SC_PAGE_SIZE") <= SWAP_LIMIT_BYTES
            and watch is not None
            and not host_reasons,
            "host": watch.report(host_reasons) if watch is not None else None,
            "swap_used_mib_before": round(swap_before / 2**20, 1) if swap_before is not None else None,
            "sampler_error": sampler.error,
        },
        "power_trace": f"{safe_label}-power.ndjson",
    }
    json_path = out / f"{safe_label}-energy.json"
    trace_path = out / f"{safe_label}-power.ndjson"
    raw_path = out / f"{safe_label}-powermetrics.txt"
    json_path.write_text(json.dumps(report, indent=1))
    with trace_path.open("w") as handle:
        for sample in samples:
            handle.write(json.dumps(_public_sample(sample, sampler.t0)) + "\n")
    raw_path.write_text("\n".join(sampler.raw) + "\n")
    _print_summary(args.label, env, workload, summary, [json_path, trace_path, raw_path])
    if invalid_reasons:
        print("INVALID RUN, do not average it into a result:", file=sys.stderr)
        for reason in invalid_reasons:
            print(f"  - {reason}", file=sys.stderr)
    if interrupted:
        return 130
    return 3 if invalid_reasons else 0


if __name__ == "__main__":
    sys.exit(main())
