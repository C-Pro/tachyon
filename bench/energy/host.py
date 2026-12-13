"""Busy-host detection for the energy bench.

Energy is measured for the whole package, so anything else that uses the CPU
or GPU while a request runs lands in J/token. The checks here look for that
load directly, with the server under test excluded by pid:

- `guard_check` asks `tools/bench-guard.sh check` (the shared bench preflight:
  another model process, the model lock, free memory) with the server's port
  allowed. A checkout whose guard script has no `check` mode reports
  `unavailable`; the load checks below still apply.
- `gpu_util` reads the GPU device utilization the way the guard does
  (`ioreg`). Before the first request the server is idle, so any utilization
  above `GPU_IDLE_MAX_PCT` is somebody else's.
- `foreign_cpu` sums the CPU use of every process outside the bench, the
  server and their children, from `top`'s second sample (the first is an
  average since boot). `FOREIGN_CPU_MAX_PCT` is half a core in `top`'s scale.
  That is a judgement, not a measured limit: a P core at full load draws a few
  watts, so half a core is a few percent of a decode's package power, below
  the spread between reps. The measured value goes to the report either way;
  `--max-foreign-cpu` moves the limit.

Nothing here needs sudo, a model or a server.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Callable

REPO = Path(__file__).resolve().parents[2]
GUARD = REPO / "tools" / "bench-guard.sh"
GPU_IDLE_MAX_PCT = 10.0
FOREIGN_CPU_MAX_PCT = 50.0
# The kernel's own task shows idle injection while the machine throttles; the
# thermal and speed-limit checks own that, so it is not "somebody else".
IGNORED_COMMANDS = ("kernel_task",)

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


def _run(argv: list[str], timeout: float = 15.0, run: Runner = subprocess.run) -> str | None:
    try:
        proc = run(argv, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout if proc.returncode == 0 else None


# ------------------------------------------------------------------- guard


def guard_supports_check(script: Path = GUARD) -> bool:
    try:
        return "check|sample|run)" in Path(script).read_text()
    except OSError:
        return False


def server_port(base_url: str) -> int | None:
    try:
        return urllib.parse.urlparse(base_url).port
    except ValueError:
        return None


def guard_check(base_url: str, script: Path = GUARD, run: Runner = subprocess.run) -> dict:
    """The shared preflight with the server's port allowed.

    Returns {"mode", "ok", "refusals"}; mode is "check" or "unavailable".
    """
    script = Path(script)
    if not script.is_file() or not guard_supports_check(script):
        return {"mode": "unavailable", "ok": True, "refusals": [],
                "note": "tools/bench-guard.sh has no check mode in this checkout"}
    argv = [str(script), "check", "--json"]
    port = server_port(base_url)
    if port:
        argv += ["--allow-port", str(port)]
    try:
        proc = run(argv, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"mode": "check", "ok": False, "refusals": [f"guard could not run: {exc}"]}
    record: dict = {}
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                record = json.loads(line)
                break
            except ValueError:
                continue
    refusals = [str(r) for r in (record.get("refusals") or [])]
    if proc.returncode != 0 and not refusals:
        refusals = [proc.stderr.strip() or "preflight failed"]
    return {"mode": "check", "ok": proc.returncode == 0 and bool(record.get("ok", True)),
            "refusals": refusals}


# ----------------------------------------------------------------- processes


def parse_ps_table(text: str) -> dict[int, int]:
    """{pid: ppid} from `ps -axo pid=,ppid=`."""
    table: dict[int, int] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and all(p.isdigit() for p in parts):
            table[int(parts[0])] = int(parts[1])
    return table


def tree_of(roots: list[int], table: dict[int, int]) -> set[int]:
    """The roots and every descendant of them."""
    out = set(roots)
    changed = True
    while changed:
        changed = False
        for pid, ppid in table.items():
            if ppid in out and pid not in out:
                out.add(pid)
                changed = True
    return out


def listener_pids(port: int | None, run: Runner = subprocess.run) -> list[int]:
    if not port:
        return []
    out = _run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"], run=run) or ""
    return [int(p) for p in out.split() if p.isdigit()]


def excluded_pids(base_url: str, run: Runner = subprocess.run) -> set[int]:
    """This process, the server and the children of both."""
    table = parse_ps_table(_run(["ps", "-axo", "pid=,ppid="], run=run) or "")
    roots = [os.getpid(), *listener_pids(server_port(base_url), run)]
    return tree_of(roots, table)


_TOP_ROW = re.compile(r"^\s*(\d+)\s+(.+?)\s+([0-9]+(?:\.[0-9]+)?)\s*$")


def parse_top(text: str) -> list[dict]:
    """Rows of the last sample of `top -l 2 -stats pid,command,cpu`."""
    rows: list[dict] = []
    for line in text.splitlines():
        if line.lstrip().startswith("PID"):
            rows = []  # a new sample starts; only the last one counts
            continue
        match = _TOP_ROW.match(line)
        if match:
            rows.append({"pid": int(match.group(1)), "command": match.group(2).strip(),
                         "cpu_pct": float(match.group(3))})
    return rows


def foreign_cpu(exclude: set[int], run: Runner = subprocess.run, top_n: int = 40) -> dict | None:
    """CPU use outside the bench and the server, in `top`'s percent-of-a-core."""
    out = _run(["top", "-l", "2", "-s", "1", "-n", str(top_n), "-o", "cpu",
                "-stats", "pid,command,cpu"], timeout=30.0, run=run)
    if out is None:
        return None
    rows = [r for r in parse_top(out)
            if r["pid"] not in exclude and r["command"] not in IGNORED_COMMANDS
            and r["command"] != "top"]
    rows.sort(key=lambda r: -r["cpu_pct"])
    return {"total_pct": round(sum(r["cpu_pct"] for r in rows), 1),
            "top": [{"command": r["command"], "cpu_pct": r["cpu_pct"]} for r in rows[:3]]}


def gpu_util(run: Runner = subprocess.run) -> float | None:
    out = _run(["ioreg", "-r", "-c", "IOAccelerator", "-d", "1"], run=run)
    if not out:
        return None
    match = re.search(r'"Device Utilization %"\s*=\s*(\d+)', out)
    return float(match.group(1)) if match else None


# -------------------------------------------------------------------- watch


class HostWatch:
    """Samples foreign load before, during and after a run and explains it."""

    def __init__(self, base_url: str, max_foreign_cpu: float = FOREIGN_CPU_MAX_PCT,
                 max_gpu_idle: float = GPU_IDLE_MAX_PCT, period_s: float = 30.0,
                 guard_script: Path = GUARD, run: Runner = subprocess.run,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.base_url = base_url
        self.max_foreign_cpu = max_foreign_cpu
        self.max_gpu_idle = max_gpu_idle
        self.period_s = period_s
        self.guard_script = guard_script
        self.run = run
        self.clock = clock
        self.guard: dict = {}
        self.gpu_idle_pct: dict[str, float | None] = {}
        self.cpu_samples: list[dict] = []
        self.guard_refusals: list[str] = []
        self._halt = threading.Event()
        self._thread: threading.Thread | None = None

    def _gpu_idle(self, repeats: int = 3) -> float | None:
        values = []
        for index in range(repeats):
            value = gpu_util(self.run)
            if value is not None:
                values.append(value)
            if index + 1 < repeats:
                time.sleep(0.5)
        return max(values) if values else None

    def preflight(self) -> list[str]:
        """Reasons the host is busy right now, before any request."""
        self.guard = guard_check(self.base_url, self.guard_script, self.run)
        reasons = [f"guard: {r}" for r in self.guard["refusals"]] if not self.guard["ok"] else []
        self.gpu_idle_pct["start"] = self._gpu_idle()
        reasons += self._cpu_reason(self.sample_cpu())
        reasons += self._gpu_reason("start")
        return reasons

    def sample_cpu(self) -> dict | None:
        sample = foreign_cpu(excluded_pids(self.base_url, self.run), self.run)
        if sample is not None:
            sample["t_s"] = round(self.clock(), 3)
            self.cpu_samples.append(sample)
        return sample

    def _cpu_reason(self, sample: dict | None) -> list[str]:
        if sample and sample["total_pct"] > self.max_foreign_cpu:
            names = ", ".join(f"{t['command']} {t['cpu_pct']:.0f}%" for t in sample["top"])
            return [f"other processes use {sample['total_pct']:.0f}% of a core "
                    f"(limit {self.max_foreign_cpu:g}%): {names}"]
        return []

    def _gpu_reason(self, when: str) -> list[str]:
        value = self.gpu_idle_pct.get(when)
        if value is not None and value > self.max_gpu_idle:
            return [f"GPU utilization {value:.0f}% with the server idle {when} "
                    f"(limit {self.max_gpu_idle:g}%)"]
        return []

    def _loop(self) -> None:
        while not self._halt.wait(self.period_s):
            self.sample_cpu()
            record = guard_check(self.base_url, self.guard_script, self.run)
            if not record["ok"]:
                self.guard_refusals += [r for r in record["refusals"]
                                        if r not in self.guard_refusals]

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> list[str]:
        """Stop sampling, take the closing samples, return every busy reason seen."""
        self._halt.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self.sample_cpu()
        record = guard_check(self.base_url, self.guard_script, self.run)
        if not record["ok"]:
            self.guard_refusals += [r for r in record["refusals"] if r not in self.guard_refusals]
        self.gpu_idle_pct["end"] = self._gpu_idle(repeats=2)
        reasons = [f"guard (during or after the run): {r}" for r in self.guard_refusals]
        worst = max(self.cpu_samples, key=lambda s: s["total_pct"], default=None)
        reasons += self._cpu_reason(worst)
        reasons += self._gpu_reason("end")
        return reasons

    def report(self, reasons: list[str]) -> dict:
        worst = max(self.cpu_samples, key=lambda s: s["total_pct"], default=None)
        return {
            "guard": self.guard,
            "guard_refusals_during_run": self.guard_refusals,
            "gpu_idle_start_pct": self.gpu_idle_pct.get("start"),
            "gpu_idle_end_pct": self.gpu_idle_pct.get("end"),
            "foreign_cpu_samples": len(self.cpu_samples),
            "foreign_cpu_max_pct": worst["total_pct"] if worst else None,
            "foreign_cpu_top": worst["top"] if worst else [],
            "limits": {"foreign_cpu_pct": self.max_foreign_cpu,
                       "gpu_idle_pct": self.max_gpu_idle},
            "busy": bool(reasons),
            "reasons": reasons,
        }
