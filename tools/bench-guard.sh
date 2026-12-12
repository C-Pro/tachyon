#!/usr/bin/env bash
# One shared preflight for every host benchmark entry point.
#
# `run` refuses to start while another model process holds the host (the model
# lock, an ondemand backend on :9011, `tachyon-cli`, a `qwen4_*` probe,
# `llama-server`, or a Python `mlx_lm` server or generator) or while free
# memory is below GUARD_PLAN_MB; `--force` (GUARD_FORCE=1) starts anyway and
# records every overridden reason in JSON. A run takes the model lock, samples
# swap-outs and GPU utilization until it exits, and exits 4 when it swapped
# more than 256 MiB.
#
# `run` is the race-free path: it holds the lock for the whole command, so a
# second guarded start is refused while the first loads. `check` (what the
# Rust probes and the Python harnesses call from inside) only looks at the
# host and takes no lock, so two unwrapped starts inside the same model-load
# window can both pass; start model-loading benches through `run`. A command
# started by `run` is recognised as the lock owner's child, so its own
# `check` does not refuse it.
#
#   tools/bench-guard.sh [--plan-mb MB] [--force] [--] COMMAND...
#   tools/bench-guard.sh check [--json] [--plan-mb MB] [--force]
#       [--allow-pid PID] [--allow-port PORT]
#   tools/bench-guard.sh sample [--json]
#
# `check` prints the preflight record as one JSON object (exit 3 when it would
# refuse); `sample` prints `{"swapouts","page_size","gpu_util","free_mb"}`.
# `run` prints `GUARD_SAMPLE` lines and a final `GUARD_JSON` line.
#
# `--allow-pid` and `--allow-port` name the process a benchmark is measuring
# (its server and its launcher), so a client-side bench is not refused by the
# model it is talking to. GUARD_WAIT=<seconds> queues for the lock instead of
# refusing; GUARD_TAG names the caller; GUARD_SAMPLE_S sets the sample period.
# GUARD_LOCK_DIR, GUARD_PROC_NAMES (space-separated process names),
# GUARD_PY_MODULE (the Python module whose servers count) and GUARD_FREE_MB (a
# number of MiB, or `none` for an unreadable measurement) replace the defaults;
# tests use them to stay independent of whatever else runs on the host. With a
# plan, a free-memory reading that cannot be taken refuses like a short one.
set -euo pipefail

LOCK="${GUARD_LOCK_DIR:-/tmp/tachyon-qwen4.lock}"
PROC_NAMES="${GUARD_PROC_NAMES-tachyon-cli qwen4_[A-Za-z0-9_]+ llama-server}"
PY_MODULE="${GUARD_PY_MODULE:-mlx_lm}"
MODE=run
WAIT="${GUARD_WAIT:-0}"
TAG="${GUARD_TAG:-bench}"
PLAN_MB="${GUARD_PLAN_MB:-0}"
FORCE="${GUARD_FORCE:-0}"
SAMPLE_S="${GUARD_SAMPLE_S:-5}"
ALLOW_PIDS=""
ALLOW_PORTS=""

case "${1:-}" in
  check|sample|run) MODE="$1"; shift ;;
esac
while [ $# -gt 0 ]; do
  case "$1" in
    --json) shift ;;  # JSON is always printed
    --force) FORCE=1; shift ;;
    --plan-mb) PLAN_MB="${2:?--plan-mb needs a value}"; shift 2 ;;
    --allow-pid) ALLOW_PIDS="$ALLOW_PIDS ${2:?--allow-pid needs a value}"; shift 2 ;;
    --allow-port) ALLOW_PORTS="$ALLOW_PORTS ${2:?--allow-port needs a value}"; shift 2 ;;
    --tag) TAG="${2:?--tag needs a value}"; shift 2 ;;
    --) shift; break ;;
    --*) echo "guard: unknown option $1" >&2; exit 2 ;;
    *) break ;;
  esac
done
case "$PLAN_MB" in
  ''|*[!0-9]*) echo "guard: --plan-mb must be a whole number of MiB" >&2; exit 2 ;;
esac
if [ "$MODE" = check ] && [ $# -gt 0 ]; then
  echo "guard: check takes no command" >&2; exit 2
fi
if [ "$MODE" = sample ] && [ $# -gt 0 ]; then
  echo "guard: sample takes no command" >&2; exit 2
fi

page_size() {
  if [ "$(uname -s)" = "Darwin" ]; then
    local p
    p=$(vm_stat 2>/dev/null | awk '/page size of/{print $8; exit}') || true
    if [ -n "${p:-}" ]; then echo "$p"; return; fi
  fi
  getconf PAGESIZE 2>/dev/null || echo 4096
}
PAGE=$(page_size)

swapouts() {
  if [ -r /proc/vmstat ]; then
    awk '/^pswpout /{print $2; found=1; exit} END{if(!found) print 0}' /proc/vmstat
  else
    vm_stat 2>/dev/null | awk '/Swapouts/{gsub(/[^0-9]/,"",$2); print $2; exit}'
  fi
}

free_mb() {
  # Test hook: a number replaces the measurement, `none` is an unreadable one.
  if [ -n "${GUARD_FREE_MB:-}" ]; then
    [ "$GUARD_FREE_MB" = none ] && return 1
    echo "$GUARD_FREE_MB"; return 0
  fi
  if [ -r /proc/meminfo ]; then
    awk '/^MemAvailable:/{print int($2/1024); exit}' /proc/meminfo
  elif [ "$(uname -s)" = "Darwin" ]; then
    vm_stat 2>/dev/null | awk -v p="$PAGE" '
      /^Pages free:/ { f=$3 }
      /^Pages inactive:/ { i=$3 }
      /^Pages speculative:/ { s=$3 }
      END {
        if (f == "") exit 1
        gsub(/[^0-9]/, "", f); gsub(/[^0-9]/, "", i); gsub(/[^0-9]/, "", s)
        print int((f + i + s) * p / 1048576)
      }'
  fi
}

gpu_util() {
  if [ "$(uname -s)" = "Darwin" ]; then
    local v
    v=$(ioreg -r -c IOAccelerator -d 1 2>/dev/null \
      | sed -n 's/.*"Device Utilization %"=\([0-9][0-9]*\).*/\1/p' | head -1) || true
    if [ -n "${v:-}" ]; then echo "$v"; return; fi
  fi
  echo null
}

# PIDs a bench is allowed to measure: its own caller ($PPID) and that caller's
# ancestors, --allow-pid and the listeners of --allow-port. tree_of prints a
# pid with its ancestors and descendants, so a server and the launcher that
# started it both count. The caller's ancestors matter for `run`: it owns the
# lock under its own pid and starts the bench as a child, whose `check` sees
# the wrapper as the lock holder. The caller's descendants are not allowed: a
# shell that started a server must not hide it from a bench started there.
PS_TABLE=$(ps -axo pid=,ppid= 2>/dev/null) || PS_TABLE=
ancestors_of() {
  local p
  p=$(echo "$PS_TABLE" | awk -v q="$1" '$1==q{print $2; exit}') || p=
  while [ -n "$p" ] && [ "$p" != "0" ] && [ "$p" != "1" ]; do
    echo "$p"
    p=$(echo "$PS_TABLE" | awk -v q="$p" '$1==q{print $2; exit}') || p=
  done
}
tree_of() {
  local root="$1"
  echo "$root"
  ancestors_of "$root"
  echo "$PS_TABLE" | awk -v r="$root" '
    { ppid[$1]=$2 }
    END {
      for (p in ppid) {
        q = p
        for (i = 0; i < 4096; i++) {
          if (q == r) { print p; break }
          if (q == "" || q == "0" || q == "1" || !(q in ppid)) break
          q = ppid[q]
        }
      }
    }'
}
ALLOWED=" $$ $PPID $(ancestors_of "$PPID" | tr '\n' ' ')"
for p in $ALLOW_PIDS; do ALLOWED="$ALLOWED $(tree_of "$p" | tr '\n' ' ')"; done
for port in $ALLOW_PORTS; do
  for p in $(lsof -nP -iTCP:"$port" -sTCP:LISTEN -t 2>/dev/null || true); do
    ALLOWED="$ALLOWED $(tree_of "$p" | tr '\n' ' ')"
  done
done
allowed() {
  case " $ALLOWED " in *" $1 "*) return 0 ;; esac
  return 1
}

# Python model servers and generators have the interpreter as their process
# name, so the name check cannot see them: `python -m mlx_lm.server`,
# `python .../mlx_lm.server` and the `mlx_lm.*` console scripts. Matched on the
# command line's first word and its module or script arguments, not on any
# text, so a shell that merely mentions the name is not a model process.
python_servers() {
  ps -axo pid=,command= 2>/dev/null | awk -v mod="$PY_MODULE" '
    function base(path,   a, n) { n = split(path, a, "/"); return a[n] }
    {
      b = base($2); hit = 0
      if (b ~ /^[Pp]ython[0-9.]*$/) {
        for (i = 3; i <= NF; i++) {
          if ($i == "-m" && ($(i + 1) == mod || index($(i + 1), mod ".") == 1)) hit = 1
          if (base($i) ~ ("^" mod "\\.(server|generate|chat|lora)$")) hit = 1
        }
      } else if (b ~ ("^" mod "\\.(server|generate|chat|lora)$")) {
        hit = 1
      }
      if (hit) print $1
    }' || true
}

busy() {
  if [ -f "$LOCK/owner" ]; then
    local pid tag
    read -r pid tag _ < "$LOCK/owner" 2>/dev/null || true
    if [ -n "${pid:-}" ] && kill -0 "$pid" 2>/dev/null && ! allowed "$pid"; then
      echo "model lock held by ${tag:-?} (pid $pid)"; return 0
    fi
  fi
  local p name
  for name in $PROC_NAMES; do
    for p in $(pgrep -x "$name" 2>/dev/null || true); do
      if ! allowed "$p"; then
        echo "model process ${p} is running"; return 0
      fi
    done
  done
  for p in $(python_servers); do
    if ! allowed "$p"; then
      echo "python model process ${p} is running"; return 0
    fi
  done
  for p in $(lsof -nP -iTCP:9011 -sTCP:LISTEN -t 2>/dev/null || true); do
    if ! allowed "$p"; then
      echo "ondemand backend on :9011 (pid $p)"; return 0
    fi
  done
  return 1
}

# REFUSALS is newline-separated; it is both the printed reason and the JSON
# record of what --force overrode.
REFUSALS=""
BUSY_WHY=""
FREE=""
collect_refusals() {
  REFUSALS=""
  FREE=""
  BUSY_WHY=$(busy || true)
  if [ -n "$BUSY_WHY" ]; then REFUSALS="$BUSY_WHY"; fi
  if [ "$PLAN_MB" -gt 0 ]; then
    FREE=$(free_mb 2>/dev/null || true)
    if [ -z "$FREE" ]; then
      # A plan that cannot be compared with the free memory is not met.
      REFUSALS="${REFUSALS:+$REFUSALS
}free memory unreadable, cannot check plan ${PLAN_MB} MiB"
    elif [ "$FREE" -lt "$PLAN_MB" ]; then
      REFUSALS="${REFUSALS:+$REFUSALS
}free ${FREE} MiB < plan ${PLAN_MB} MiB"
    fi
  fi
}

json_clean() {
  local text="${1//\"/}"
  printf '%s' "${text//\\/}"
}
json_strings() {
  local first=1 out= line
  while IFS= read -r line; do
    [ -n "$line" ] || continue
    [ "$first" -eq 1 ] || out="$out,"
    out="$out\"$(json_clean "$line")\""
    first=0
  done <<EOF
$REFUSALS
EOF
  printf '[%s]' "$out"
}
json_opt_num() { if [ -n "$1" ]; then printf '%s' "$1"; else printf 'null'; fi; }
json_bool() { if [ "$1" = 1 ]; then printf 'true'; else printf 'false'; fi; }

swapout_snapshot() { local s; s=$(swapouts || true); printf '%s' "${s:-0}"; }

if [ "$MODE" = check ]; then
  collect_refusals
  OK=0
  if [ -z "$REFUSALS" ] || [ "$FORCE" = 1 ]; then OK=1; fi
  printf '{"ok":%s,"forced":%s,"plan_mb":%s,"free_mb":%s,"busy":%s,"refusals":%s,"swapouts":%s,"page_size":%s,"gpu_util":%s}\n' \
    "$(json_bool "$OK")" "$(json_bool "$FORCE")" "$PLAN_MB" "$(json_opt_num "$FREE")" \
    "$([ -z "$BUSY_WHY" ] && echo null || printf '"%s"' "$(json_clean "$BUSY_WHY")")" \
    "$(json_strings)" "$(swapout_snapshot)" "$PAGE" "$(gpu_util || true)"
  if [ "$OK" = 0 ]; then
    printf 'guard: refusing: %s\n' "$(echo "$REFUSALS" | tr '\n' ';')" >&2
    exit 3
  fi
  if [ "$FORCE" = 1 ] && [ -n "$REFUSALS" ]; then
    printf 'guard: FORCED past: %s\n' "$(echo "$REFUSALS" | tr '\n' ';')" >&2
  fi
  exit 0
fi

if [ "$MODE" = sample ]; then
  printf '{"swapouts":%s,"page_size":%s,"gpu_util":%s,"free_mb":%s}\n' \
    "$(swapout_snapshot)" "$PAGE" "$(gpu_util || true)" "$(json_opt_num "$(free_mb 2>/dev/null || true)")"
  exit 0
fi

if [ $# -eq 0 ]; then
  echo "guard: no command to run" >&2
  exit 2
fi

# ---- run: memory preflight, then the model lock, then the command.
FREE=$(free_mb 2>/dev/null || true)
if [ "$PLAN_MB" -gt 0 ] && { [ -z "$FREE" ] || [ "$FREE" -lt "$PLAN_MB" ]; }; then
  if [ -z "$FREE" ]; then
    REFUSALS="free memory unreadable, cannot check plan ${PLAN_MB} MiB"
  else
    REFUSALS="free ${FREE} MiB < plan ${PLAN_MB} MiB"
  fi
  if [ "$FORCE" != 1 ]; then
    echo "guard: $REFUSALS; refusing (--force overrides)" >&2
    exit 3
  fi
  echo "guard: FORCED: $REFUSALS" >&2
fi

take() {
  # A lock left by a killed guard (owner pid gone) is stale; the ondemand
  # server's lock has no owner file and is never touched here.
  if [ -f "$LOCK/owner" ]; then
    read -r pid _ < "$LOCK/owner" || true
    if [ -n "${pid:-}" ] && ! kill -0 "$pid" 2>/dev/null; then
      rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null || true
    fi
  fi
  mkdir "$LOCK" 2>/dev/null
}
deadline=$(( $(date +%s) + WAIT ))
# OWN_LOCK is 1 only when this run created the lock directory. A forced run
# that finds the lock held by a live owner runs without it and never writes to
# or removes the other owner's lock.
OWN_LOCK=0
while :; do
  why=$(busy || true)
  if [ -z "$why" ] && take; then OWN_LOCK=1; break; fi
  if [ "$FORCE" = 1 ]; then
    if [ -n "$why" ]; then
      REFUSALS="${REFUSALS:+$REFUSALS
}$why"
      echo "guard: FORCED past: $why" >&2
    fi
    if mkdir "$LOCK" 2>/dev/null; then
      OWN_LOCK=1
    else
      echo "guard: FORCED without the model lock (held elsewhere)" >&2
    fi
    break
  fi
  [ -z "$why" ] && why="lock held by $(cat "$LOCK/owner" 2>/dev/null || echo ondemand)"
  if [ "$(date +%s)" -ge "$deadline" ]; then echo "guard: $why; refusing" >&2; exit 3; fi
  sleep 15
done
if [ "$OWN_LOCK" = 1 ]; then echo "$$ $TAG $(date +%T)" > "$LOCK/owner"; fi

export MLX_MAX_MB_PER_BUFFER="${MLX_MAX_MB_PER_BUFFER:-2048}"
export MLX_MAX_OPS_PER_BUFFER="${MLX_MAX_OPS_PER_BUFFER:-60}"

S0=$(swapout_snapshot)
START_EPOCH=$(date +%s)
SAMPLER=
cleanup() {
  if [ -n "${SAMPLER:-}" ]; then
    kill "$SAMPLER" 2>/dev/null || true
    wait "$SAMPLER" 2>/dev/null || true
  fi
  if [ "$OWN_LOCK" = 1 ]; then
    rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM

echo "guard: [$TAG] start $(date +%T) gpu=$(gpu_util || true) load=$(sysctl -n vm.loadavg 2>/dev/null || uptime)" >&2
(
  while :; do
    sleep "$SAMPLE_S"
    s=$(swapout_snapshot)
    g=$(gpu_util || true)
    printf 'GUARD_SAMPLE {"t_s":%s,"swapouts":%s,"gpu_util":%s}\n' \
      "$(( $(date +%s) - START_EPOCH ))" "$s" "${g:-null}"
  done
) &
SAMPLER=$!

set +e
"$@"
rc=$?
set -e

S1=$(swapout_snapshot)
DELTA=$(( S1 - S0 ))
[ "$DELTA" -lt 0 ] && DELTA=0
BYTES=$(( DELTA * PAGE ))
LIMIT=$(( 256 * 1024 * 1024 ))
INVALID=0
REASON=null
if [ "$BYTES" -gt "$LIMIT" ]; then
  INVALID=1
  REASON="\"swapped $(( BYTES / 1048576 )) MiB during the run\""
fi
echo "METRIC swapouts=$DELTA rc=$rc end=$(date +%T) gpu=$(gpu_util || true)"
printf 'GUARD_JSON {"ok":true,"forced":%s,"plan_mb":%s,"free_mb":%s,"busy":null,"refusals":%s,"swapouts_delta":%s,"swapout_bytes":%s,"invalid":%s,"invalid_reason":%s}\n' \
  "$(json_bool "$FORCE")" "$PLAN_MB" "$(json_opt_num "$FREE")" "$(json_strings)" \
  "$DELTA" "$BYTES" "$(json_bool "$INVALID")" "$REASON"
[ "$rc" -eq 0 ] || exit "$rc"
[ "$INVALID" -eq 0 ] || { echo "guard: swapped, run invalid" >&2; exit 4; }
