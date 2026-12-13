#!/usr/bin/env bash
# MLX version comparison on a fixed step set (issue #47).
#
# Builds one tachyon-bench per MLX version (each links its own libmlx), then
# measures the fixed workloads interleaved ABBA with the shared benchmark
# guard, and writes a JSON + Markdown report. Screening only: a cross-version
# run cannot keep the same token hash that CONTRIBUTING.md requires for a speed
# claim, so it shows direction and shape, never a gate.
#
# Required (macOS, Apple Silicon, 32 GB Qwen4 checkpoint):
#   MLX_A_ROOT=<venv>/lib/python3.15/site-packages/mlx   baseline package dir
#   MLX_B_ROOT=<same for the other version>              candidate package dir
#
# MLX_A_SRC / MLX_B_SRC: a source checkout to build that arm from (default:
# this one). A bump that changes the engine to build with the new MLX cannot
# build the old one from the same tree: check out the base commit in a git
# worktree and name it in MLX_A_SRC. Each arm's revision goes to meta.json.
#
# Optional: BUILD_ONLY=1 (build both arms and prove they load two different
# libmlx, then stop: no checkpoint, no model, nothing measured; use it to
# check a pair of MLX versions builds before the long run), MLX_A_LABEL,
# MLX_B_LABEL, OUT (must be new or empty), REPS=6
# (even: complete AB/BA blocks), PROFILE_RUNS=$REPS (even), COOLDOWN=2,
# TOKENS=128, BATCH=8, BATCH_TOKENS=64, PREFILL=2048, PROFILE_REPS=3,
# GUARD_WAIT=900.
#
# Usage: bench/mlx-versions/run.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"

fail() {
  echo "mlx-versions: $*" >&2
  exit 2
}

: "${MLX_A_ROOT:?set MLX_A_ROOT to the baseline mlx package dir}"
: "${MLX_B_ROOT:?set MLX_B_ROOT to the candidate mlx package dir}"
[ "$(uname -s)" = Darwin ] || fail "this bench needs macOS (Metal and tools/bench-guard.sh)"

# dyld lets DYLD_LIBRARY_PATH and friends override the rpath, which would make
# both arms load one libmlx. Drop them for the whole run and record that.
DYLD_DROPPED=$(compgen -e | grep '^DYLD_' | tr '\n' ' ' || true)
for v in $DYLD_DROPPED; do unset "$v"; done

MLX_A_ROOT=$(cd "$MLX_A_ROOT" && pwd)
MLX_B_ROOT=$(cd "$MLX_B_ROOT" && pwd)
for r in "$MLX_A_ROOT" "$MLX_B_ROOT"; do
  [ -f "$r/include/mlx/mlx.h" ] || fail "$r: include/mlx/mlx.h missing"
  [ -f "$r/lib/libmlx.dylib" ] || fail "$r: lib/libmlx.dylib missing"
done

mlx_version() {
  local root=$1 dist
  dist=$(ls -d "$(dirname "$root")"/mlx-*.dist-info 2>/dev/null | head -1)
  [ -n "$dist" ] || fail "no mlx-*.dist-info beside $root"
  sed -n 's/^Version: //p' "$dist/METADATA"
}

A_VER=$(mlx_version "$MLX_A_ROOT")
B_VER=$(mlx_version "$MLX_B_ROOT")
TAG_A=${MLX_A_LABEL:-mlx-$A_VER}
TAG_B=${MLX_B_LABEL:-mlx-$B_VER}
[ "$TAG_A" != "$TAG_B" ] || fail "set MLX_A_LABEL/MLX_B_LABEL: both arms would be labelled $TAG_A"
[[ "$TAG_A$TAG_B" =~ ^[A-Za-z0-9._-]+$ ]] || fail "labels may only use A-Za-z0-9._-"

REPS=${REPS:-6}
COOLDOWN=${COOLDOWN:-2}
TOKENS=${TOKENS:-128}
BATCH=${BATCH:-8}
BATCH_TOKENS=${BATCH_TOKENS:-64}
PREFILL=${PREFILL:-2048}
PROFILE_REPS=${PROFILE_REPS:-3}
PROFILE_RUNS=${PROFILE_RUNS:-$REPS}
GUARD_WAIT=${GUARD_WAIT:-900}
OUT=${OUT:-runs/$(date +%Y-%m-%d)/mlx-versions}

# Alternating AB / BA needs whole pairs, or one arm runs first more often.
for knob in REPS PROFILE_RUNS; do
  n=${!knob}
  if ! [[ "$n" =~ ^[0-9]+$ ]] || ((n < 2 || n % 2)); then
    fail "$knob=$n: use an even number >= 2"
  fi
done
# Leftover logs from an earlier run would be summarized with the new ones.
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT")" ]; then
  fail "$OUT is not empty: set OUT to a new directory"
fi

BUILD_ONLY=${BUILD_ONLY:-0}
CKPT=${TACHYON_QWEN4_DIR:-$HOME/.cache/qwen4-35b}
if [ "$BUILD_ONLY" != 1 ]; then
  [ -f "$CKPT/model.safetensors.index.json" ] || fail "checkpoint index missing in $CKPT"
fi
if [ -n "${TACHYON_QWEN4_DIR:-}" ]; then
  export TACHYON_QWEN4_DIR
fi

mkdir -p "$OUT/logs"
OUT=$(cd "$OUT" && pwd)
IDS=$OUT/prompt-$PREFILL.json
python3 bench/mlx-versions/prompt.py "$PREFILL" > "$IDS"

# Fixed environment for every arm: no prefix reuse (each 2k arm prefills all
# 2048 tokens), and the guard sets the buffer caps if unset.
export TACHYON_PREFIX=0
export MLX_MAX_MB_PER_BUFFER=${MLX_MAX_MB_PER_BUFFER:-2048}
export MLX_MAX_OPS_PER_BUFFER=${MLX_MAX_OPS_PER_BUFFER:-60}

MLX_A_SRC=${MLX_A_SRC:-$ROOT}
MLX_B_SRC=${MLX_B_SRC:-$ROOT}
for src in "$MLX_A_SRC" "$MLX_B_SRC"; do
  [ -f "$src/rust/Cargo.toml" ] || fail "$src: not a tachyon checkout (rust/Cargo.toml missing)"
done
MLX_A_SRC=$(cd "$MLX_A_SRC" && pwd)
MLX_B_SRC=$(cd "$MLX_B_SRC" && pwd)
src_rev() { git -C "$1" rev-parse HEAD 2>/dev/null || echo unknown; }

build_arm() {
  local root=$1 tag=$2 src=$3
  echo "== build $tag (MLX $(mlx_version "$root"), source $(src_rev "$src"))"
  (
    cd "$src/rust"
    MLX_ROOT="$root" CARGO_TARGET_DIR="$OUT/target-$tag" \
      cargo build --locked --release -p tachyon-bench \
      --bin qwen4_speed --bin qwen4_batch_exact --bin qwen4_profile
  )
}

build_arm "$MLX_A_ROOT" "$TAG_A" "$MLX_A_SRC"
build_arm "$MLX_B_ROOT" "$TAG_B" "$MLX_B_SRC"

# The linked MLX comes from the rpath the build script wrote for MLX_ROOT. Check
# that each arm's binaries resolve that arm's libmlx and that the two differ.
arm_spec() { # tag root
  local spec=$1:$2 bin
  local b=$OUT/target-$1/release
  for bin in qwen4_speed qwen4_batch_exact qwen4_profile; do
    [ -x "$b/$bin" ] || fail "$b/$bin missing after build"
    spec+=:$b/$bin
  done
  printf '%s' "$spec"
}
python3 bench/mlx-versions/libmlx.py check --out "$OUT/libmlx.json" \
  --arm "$(arm_spec "$TAG_A" "$MLX_A_ROOT")" --arm "$(arm_spec "$TAG_B" "$MLX_B_ROOT")" \
  || fail "the two arms do not load two different libmlx; nothing was measured"

if [ "$BUILD_ONLY" = 1 ]; then
  echo "mlx-versions: BUILD_ONLY: both arms built and load different libmlx; nothing measured"
  echo "run dir: $OUT"
  exit 0
fi

guard() {
  GUARD_TAG="mlx-$1" GUARD_WAIT="$GUARD_WAIT" tools/bench-guard.sh "${@:2}"
}

run_wl() { # workload tag logfile
  local wl=$1 tag=$2 log=$3
  local b=$OUT/target-$tag/release # separate: bash 3.2 expands $tag before it is set
  case $wl in
    decode-b1)
      guard "$tag" env TACHYON_TOKENS="$TOKENS" TACHYON_REPS=1 \
        "$b/qwen4_speed" > "$log" 2>&1
      ;;
    decode-b8)
      guard "$tag" env TACHYON_BATCH="$BATCH" TACHYON_TOKENS="$BATCH_TOKENS" \
        TACHYON_BATCH_REPS=1 "$b/qwen4_batch_exact" > "$log" 2>&1
      ;;
    prefill-2k)
      guard "$tag" env TACHYON_PROMPT_IDS="$IDS" TACHYON_TOKENS=8 TACHYON_REPS=1 \
        "$b/qwen4_speed" > "$log" 2>&1
      ;;
    *) fail "unknown workload $wl" ;;
  esac
}

# Per-operation host time: build / encode / wait / total. The decode step and
# its components come from qwen4_profile; the 2048-token prefill from the offset
# stage profiler with the same ids prompt.py wrote.
run_profile() { # profile tag logfile
  local prof=$1 tag=$2 log=$3
  local b=$OUT/target-$tag/release
  case $prof in
    op-step)
      guard "$tag" env TACHYON_PROFILE_FULL_ONLY=1 "$b/qwen4_profile" > "$log" 2>&1
      ;;
    op-components)
      guard "$tag" "$b/qwen4_profile" > "$log" 2>&1
      ;;
    op-prefill)
      guard "$tag" env TACHYON_PROFILE_OFFSETS=0 TACHYON_PREFILL_CHUNK="$PREFILL" \
        TACHYON_PROFILE_BUILD="$PREFILL" TACHYON_REPS="$PROFILE_REPS" \
        "$b/qwen4_profile" > "$log" 2>&1
      ;;
    *) fail "unknown profile $prof" ;;
  esac
}

mkdir -p "$OUT/logs/decode-b1" "$OUT/logs/decode-b8" "$OUT/logs/prefill-2k"

WORKLOADS=(decode-b1 decode-b8 prefill-2k)
for wl in "${WORKLOADS[@]}"; do
  # One discarded warmup per arm, then measured reps alternating ABBA.
  run_wl "$wl" "$TAG_A" "$OUT/logs/$wl/$TAG_A-warmup.log"
  sleep "$COOLDOWN"
  run_wl "$wl" "$TAG_B" "$OUT/logs/$wl/$TAG_B-warmup.log"
  sleep "$COOLDOWN"
  for ((rep = 1; rep <= REPS; rep++)); do
    if ((rep % 2)); then
      order=("$TAG_A" "$TAG_B")
    else
      order=("$TAG_B" "$TAG_A")
    fi
    for tag in "${order[@]}"; do
      run_wl "$wl" "$tag" "$OUT/logs/$wl/$tag-r$rep.log"
      sleep "$COOLDOWN"
    done
  done
done

for prof in op-step op-components op-prefill; do
  mkdir -p "$OUT/logs/$prof"
  n=0
  for ((blk = 1; blk <= PROFILE_RUNS; blk++)); do
    if ((blk % 2)); then
      order=("$TAG_A" "$TAG_B")
    else
      order=("$TAG_B" "$TAG_A")
    fi
    for tag in "${order[@]}"; do
      n=$((n + 1))
      run_profile "$prof" "$tag" "$OUT/logs/$prof/$tag-$n.log"
      sleep "$COOLDOWN"
    done
  done
done

META_A_LABEL="$TAG_A" META_B_LABEL="$TAG_B" \
META_A_VER="$A_VER" META_B_VER="$B_VER" \
META_A_REV="$(src_rev "$MLX_A_SRC")" META_B_REV="$(src_rev "$MLX_B_SRC")" \
META_A_ROOT="$MLX_A_ROOT" META_B_ROOT="$MLX_B_ROOT" \
META_OUT="$OUT/meta.json" META_CKPT="$CKPT" \
META_REPS="$REPS" META_PROFILE_RUNS="$PROFILE_RUNS" META_DYLD_DROPPED="$DYLD_DROPPED" \
META_LIBMLX="$OUT/libmlx.json" META_COOLDOWN="$COOLDOWN" META_TOKENS="$TOKENS" \
META_BATCH="$BATCH" META_BATCH_TOKENS="$BATCH_TOKENS" META_PREFILL="$PREFILL" \
python3 - <<'PY'
import json, os, subprocess

def sh(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None

ckpt = os.environ["META_CKPT"]
index = os.path.join(ckpt, "model.safetensors.index.json")
meta = {
    "schema": "tachyon.mlx-versions/run/1",
    "baseline": {
        "label": os.environ["META_A_LABEL"],
        "mlx_version": os.environ["META_A_VER"],
        "revision": os.environ["META_A_REV"],
        "root": os.environ["META_A_ROOT"],
    },
    "candidate": {
        "label": os.environ["META_B_LABEL"],
        "mlx_version": os.environ["META_B_VER"],
        "revision": os.environ["META_B_REV"],
        "root": os.environ["META_B_ROOT"],
    },
    "host": {
        "os": sh("sw_vers", "-productVersion"),
        "model": sh("sysctl", "-n", "hw.model"),
        "arch": sh("uname", "-m"),
        "uname": sh("uname", "-a"),
    },
    "rustc": sh("rustc", "-V"),
    "checkpoint": {
        "dir": ckpt,
        "index_sha256": (sh("shasum", "-a", "256", index) or "").split()[0] or None,
    },
    "workloads": {
        "decode-b1": {"tokens": int(os.environ["META_TOKENS"]), "batch": 1},
        "decode-b8": {
            "tokens": int(os.environ["META_BATCH_TOKENS"]),
            "batch": int(os.environ["META_BATCH"]),
        },
        "prefill-2k": {"tokens": int(os.environ["META_PREFILL"])},
    },
    "protocol": {
        "warmup": 1,
        "reps": int(os.environ["META_REPS"]),
        "cooldown_s": int(os.environ["META_COOLDOWN"]),
        "order": "ABBA alternating",
        "gate": False,
    },
    "command": "bench/mlx-versions/run.sh",
    # Names only; the values can be paths. They were unset before the run.
    "dyld_unset": os.environ["META_DYLD_DROPPED"].split(),
}
with open(os.environ["META_LIBMLX"]) as f:
    meta["libmlx"] = json.load(f)["arms"]
meta["protocol"]["profile_runs"] = int(os.environ["META_PROFILE_RUNS"])
with open(os.environ["META_OUT"], "w") as f:
    json.dump(meta, f, indent=1, sort_keys=True)
    f.write("\n")
PY

python3 bench/mlx-versions/summarize.py "$OUT" \
  --out "$OUT/report.json" --markdown "$OUT/report.md" --attest "$OUT/attest"
echo "bump report (commit it): $OUT/attest/mlx-$A_VER-to-$B_VER"
echo "run dir: $OUT"
cat "$OUT/report.md"
