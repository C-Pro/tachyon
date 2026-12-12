# MLX version comparison

Reproducible per-step and per-operation comparison of two MLX releases on one
Apple Silicon host, for a fixed step set. The harness lives in
`bench/mlx-versions/` and reuses the existing bench binaries; it adds no second
harness.

**This is a screening series, not a gate.** A speed claim in `CONTRIBUTING.md`
needs the same token hash in both arms; MLX releases dispatch quantized matmuls
differently, so a cross-version run can show direction and shape, never a
decision. Report it as screening.

## Fixed step set

| id | binary | step | command knobs |
|---|---|---|---|
| `decode-b1` | `qwen4_speed` | one decode step, one sequence, canonical 34-token chat prompt | `TACHYON_TOKENS=128 TACHYON_REPS=1` |
| `decode-b8` | `qwen4_batch_exact` | one batched decode step, 8 sessions | `TACHYON_BATCH=8 TACHYON_TOKENS=64 TACHYON_BATCH_REPS=1` |
| `prefill-2k` | `qwen4_speed` | one 2048-token prefill | `TACHYON_PROMPT_IDS=<ids> TACHYON_TOKENS=8 TACHYON_REPS=1` |
| `decode-step` | `qwen4_profile` | host split of one decode step (build / encode / wait) | `TACHYON_PROFILE_FULL_ONLY=1` |
| `decode-components` | `qwen4_profile` | host split of the step's subgraphs | none |
| `prefill-2048` | `qwen4_profile` | host split of one 2048-token chunk by layer stage | `TACHYON_PROFILE_OFFSETS=0 TACHYON_PREFILL_CHUNK=2048 TACHYON_PROFILE_BUILD=2048` |

`bench/mlx-versions/prompt.py 2048` writes the synthetic prompt ids. They are
the sequence `qwen4_profile` builds for `TACHYON_PROFILE_OFFSETS` (a 64-bit LCG
seeded with `0x5eed0001`), so the wall-time prefill and the stage profile
prefill the same ids. The single-sequence arms use the golden chat prompt.

Per step:

- `decode-b1`: `decode_ms_per_tok` from `qwen4_speed`.
- `decode-b8`: `batch * 1000 / batch_tok_s`, where `batch_tok_s` is the
  interleaved aggregate rate `qwen4_batch_exact` prints after its exactness
  check.
- `prefill-2k`: `prefill_ms` for the 2048-token prompt. Prefix reuse is
disabled for the whole series (`TACHYON_PREFIX=0`), so the measured rep
prefills all 2048 tokens instead of continuing from a warmup snapshot.

The batch arm also prints its own token/logit equality check against serial
decode; the profile arm reports `build_ms` (graph construction), `encode_ms`
(`async_eval` host encoding) and `wait_ms` (device completion) per row. The
existing harness has no per-operation profile for batched decode, so
`decode-b8` is step wall time only; the `decode-step` and
`decode-components` rows are the host-time evidence.

## Build

Each arm needs its own binary: `tachyon-mlx` compiles MLX kernels from the
headers of the MLX it links, and the build script puts that version's `lib` on
the rpath. Two pinned virtual environments, one per release:

```sh
python3 -m venv .venv-mlx-0.32.4
.venv-mlx-0.32.4/bin/pip install mlx==0.32.4
python3 -m venv .venv-mlx-0.32.5
.venv-mlx-0.32.5/bin/pip install mlx==0.32.5
```

The `mlx` package directory inside each environment is the `MLX_ROOT`:

```sh
MLX_A_ROOT="$PWD/.venv-mlx-0.32.4/lib/python3.15/site-packages/mlx"
MLX_B_ROOT="$PWD/.venv-mlx-0.32.5/lib/python3.15/site-packages/mlx"
```

Adjust the Python directory if the venv name differs. `run.sh` unsets every
`DYLD_*` variable for the whole run (dyld lets `DYLD_LIBRARY_PATH` override the
rpath, which would load one libmlx in both arms), then reads each binary's
`LC_RPATH` entries with `otool` and refuses to measure unless every binary
resolves its own arm's `lib/libmlx.dylib` and the two arms resolve different
files with different contents. The resolved libraries (sha256) and the unset
variable names go to `meta.json` and `libmlx.json`. Both arms build from the
same checkout by default: same source revision, same `Cargo.lock`, same model,
same quantisation, same prompt ids (`MLX_A_SRC` and `MLX_B_SRC` name another
checkout per arm, see "Bumping MLX").

## Run

```sh
mkdir -p runs

MLX_A_ROOT="$PWD/.venv-mlx-0.32.4/lib/python3.15/site-packages/mlx" \
MLX_B_ROOT="$PWD/.venv-mlx-0.32.5/lib/python3.15/site-packages/mlx" \
  caffeinate -i bench/mlx-versions/run.sh > runs/mlx-versions.log 2>&1
```

`caffeinate -i <command>` keeps the host awake only while the command runs.

Defaults: 6 measured reps, 1 discarded warmup per arm, 2 s cooldown, order
`ABBA` alternating, `TACHYON_TOKENS=128`, `BATCH=8`, `BATCH_TOKENS=64`,
`PREFILL=2048`, `PROFILE_REPS=3`, `PROFILE_RUNS=$REPS`. `REPS` and
`PROFILE_RUNS` must be even so every arm starts first equally often; the
per-operation tables are built from `PROFILE_RUNS` runs per arm (each loads the
model), and the report prints `n` and the min..max of the total. `OUT`
defaults to `runs/<date>/mlx-versions` and must be new or empty, so logs from
an earlier run are never summarized with this one; every knob is an
environment variable named at the top of `run.sh`.

Each process runs through `tools/bench-guard.sh`, which takes the model lock,
sets the MLX buffer caps, and fails the series past its swap budget. Output:

```text
runs/<date>/mlx-versions/
  meta.json                 versions, host, checkpoint, protocol, command, libmlx
  libmlx.json               which libmlx each binary resolves
  prompt-2048.json          the fixed synthetic ids
  logs/decode-b1/           <arm>-warmup.log, <arm>-r1.log, ...
  logs/decode-b8/
  logs/prefill-2k/
  logs/decode-step/         profile logs, PROFILE_RUNS per arm
  logs/decode-components/
  logs/prefill-2048/
  report.json
  report.md
```

`run.sh` calls the summarizer at the end. To re-render an existing directory:

```sh
python3 bench/mlx-versions/summarize.py runs/<date>/mlx-versions \
  --out runs/<date>/mlx-versions/report.json \
  --markdown runs/<date>/mlx-versions/report.md
```

The summarizer parses only measured lines; a missing arm or metric aborts
instead of printing a blank. `python3 bench/mlx-versions/summarize.py --selftest`
checks the parser and the delta arithmetic without a model and is the part
that can run in CI on any host, as is `libmlx.py --selftest`.

An A/A series (the same release in both arms) is refused: the libmlx check
sees one library and stops before measuring, so a null result cannot be passed
off as a version comparison.

## Report

`report.json` carries `schema: tachyon.mlx-versions/1`, the two arms, the
environment block, and for each workload `step_ms`, `tok_s`, `tokens_per_step`,
the token-hash comparison, and `min` / `median` / `max` over the measured reps.
Steps are compared as `(candidate - baseline) / baseline`. The report does not
decide what counts as noise: when the A and B `min..max` ranges overlap, read
the delta as no change. `tripwires` lists within-arm failures: a token hash
that is not the same in every rep of one arm, or a batch run whose tokens did
not equal serial decode in every session of every rep.

`report.md` is the pull-request comment:

```markdown
## MLX version comparison (screening)

- baseline: `<label>` (MLX `<version>`)
- candidate: `<label>` (MLX `<version>`)
- host: `<host model>` / `<os>` / `<arch>`
- checkpoint: index sha256 `<sha256>`
- protocol: warmup 1, reps 5, cooldown 2 s, ABBA alternating

- libmlx loaded: `<label>` sha256 `<digest>`; `<label>` sha256 `<digest>`

| workload | tokens/step | step A ms | step B ms | delta step | tok/s A | tok/s B | delta tok/s | tokens A vs B | within each arm |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| ... | ... | ... | ... | ... | ... | ... | ... | same/differ | A stable, B stable / exact A 8/8, B 8/8 |

### Within-arm checks

- `<workload>` step spread: A `<min>..<max>` ms, B `<min>..<max>` ms

### Per-operation host time

| op | build A | build B | delta build | encode A | encode B | delta encode | wait A | wait B | delta wait | total A | total B | delta total | n A/B | total A min..max | total B min..max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ... |

decision: **screening only** - a cross-MLX-version series is not a gate
```

`report.json` holds the machine paths of the run; do not commit it. The public
part is `attest/mlx-<old>-to-<new>/` (`attest.json` and `report.md`), which
`run.sh` writes and a bump commits (see "Bumping MLX"). State the exact release
pair, the host, and that the batch row has no host-op split; a PR that changes
inference code should pair this with a same-version gate series.

Two readings matter:

- **step delta** answers "did this release move the per-step cost"; direction
  only, because the environment differs by design.
- **token hash** is a within-arm tripwire, printed per arm in the table and
  under "Within-arm checks". Across releases it is expected to
  change: MLX 0.32.5 dispatches some quantized matmuls differently, so a
  cross-version hash mismatch is a parity question, not a benchmark failure.

## Bumping MLX

The MLX version is pinned as `MLX_VERSION` in `.github/workflows/ci.yml`
(the canonical pin), `release.yml` and `fuzz.yml`, and as `mlx==X` in
`README.md`, `CONTRIBUTING.md`, `AGENTS.md` and `rust/README.md`. A pull
request that changes the pin runs this series on the old and the new release
and commits the result:

```sh
# 1. one environment per release (the old one is the current pin), and the
#    base commit as a second checkout when the change makes the engine build
#    only with the new MLX (the old arm then builds from the base)
python3 -m venv .venv-mlx-OLD && .venv-mlx-OLD/bin/pip install mlx==OLD
python3 -m venv .venv-mlx-NEW && .venv-mlx-NEW/bin/pip install mlx==NEW
git worktree add --detach ../tachyon-base origin/main
# 2. optional, a few minutes of builds per arm and no model: do the two arms
#    build and load different libmlx?
BUILD_ONLY=1 CARGO_BUILD_JOBS=2 MLX_A_ROOT=... MLX_B_ROOT=... \
  MLX_A_SRC=../tachyon-base OUT=runs/check nice -n 19 bench/mlx-versions/run.sh
# 3. the series, on a quiet machine, with the 32 GB checkpoint
MLX_A_ROOT=... MLX_B_ROOT=... MLX_A_SRC=../tachyon-base OUT=runs/bump \
  caffeinate -i bench/mlx-versions/run.sh
# 4. commit the public part with the pin change, in the same pull request
mkdir -p bench/mlx-versions/reports
cp -R runs/bump/attest/mlx-OLD-to-NEW bench/mlx-versions/reports/
```

`MLX_A_SRC` and `MLX_B_SRC` name the source checkout each arm builds from
(default: this one); their revisions go to `meta.json` and the attestation.
Without `MLX_A_SRC`, a tree that no longer compiles against the old MLX cannot
build the baseline arm (a build failure, not a measurement: the current tree
already fails against 0.32.4 in `bridge.cc`, which uses 0.32.5's
`fast::CompileOptions`).

Step 3 writes `attest/mlx-OLD-to-NEW/{attest.json,report.md}` without paths,
host names or dates. The `mlx-bump` job in `ci.yml` enforces what a hosted
runner can: every file that pins MLX names the same version, and when the
pin differs from the base branch's, `bench/mlx-versions/reports/mlx-OLD-to-NEW/`
exists and `bump.py` accepts it: the versions match the bump, the two arms
loaded libmlx with different digests, at least 5 repetitions per step and per
operation in both arms, all three steps (decode at batch 1 and 8, the 2k
prefill) and the per-operation host time present, and no within-arm tripwire.
The check cannot see whether the run happened, and the deltas do not decide
the merge: the reviewer reads the per-step delta and the per-operation host
time in `report.md`, and a regression is a question for the pull request, not
an automatic failure.

## CI

No CI job runs the series: it needs Apple Silicon, Metal, the 32 GB checkpoint
and an otherwise quiet GPU. The python job runs the portable checks of the
summarizer, the libmlx resolver and the bump check:

```sh
python3 bench/mlx-versions/summarize.py --selftest
python3 bench/mlx-versions/libmlx.py --selftest
python3 -m unittest discover -s bench/mlx-versions -p 'test_*.py' -v
```

The `mlx-bump` job (pull requests only) runs
`python3 bench/mlx-versions/bump.py check --base "$BASE_SHA"` with the base
commit passed through the environment; it reads no pull request text and
needs no token. It is a required check only if branch protection lists it.
The report itself is produced by a maintainer on the benchmark host; do not
substitute invented numbers or a same-host run on a different MLX release.
