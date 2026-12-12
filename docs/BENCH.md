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

Adjust the Python directory if the venv name differs. Both arms build from the
same checkout: same source revision, same `Cargo.lock`, same model, same
quantisation, same prompt ids.

## Run

```sh
mkdir -p runs
caffeinate -dimsu &

MLX_A_ROOT="$PWD/.venv-mlx-0.32.4/lib/python3.15/site-packages/mlx" \
MLX_B_ROOT="$PWD/.venv-mlx-0.32.5/lib/python3.15/site-packages/mlx" \
  bench/mlx-versions/run.sh > runs/mlx-versions.log 2>&1
```

Defaults: 5 measured reps, 1 discarded warmup per arm, 2 s cooldown, order
`ABBA` alternating, `TACHYON_TOKENS=128`, `BATCH=8`, `BATCH_TOKENS=64`,
`PREFILL=2048`, `PROFILE_REPS=3`. `OUT` defaults to
`runs/<date>/mlx-versions`; every knob is an environment variable named at the
top of `run.sh`.

Each process runs through `tools/bench-guard.sh`, which takes the model lock,
sets the MLX buffer caps, and fails the series past its swap budget. Output:

```text
runs/<date>/mlx-versions/
  meta.json                 versions, host, checkpoint, protocol, command
  prompt-2048.json          the fixed synthetic ids
  logs/decode-b1/           <arm>-warmup.log, <arm>-r1.log, ...
  logs/decode-b8/
  logs/prefill-2k/
  logs/decode-step/         profile logs, one pair per arm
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
that can run in CI on any host.

An A/A null series is the pipeline smoke test: build both arms from the same
environment and set `MLX_A_LABEL=null-a MLX_B_LABEL=null-b`.

## Report

`report.json` carries `schema: tachyon.mlx-versions/1`, the two arms, the
environment block, and for each workload `step_ms`, `tok_s`, `tokens_per_step`,
the token-hash comparison, and `min` / `median` / `max` over the measured reps.
Steps are compared as `(candidate - baseline) / baseline`; ties and deltas
inside the noise are read as no change, per the contract.

`report.md` is the pull-request comment:

```markdown
## MLX version comparison (screening)

- baseline: `<label>` (MLX `<version>`)
- candidate: `<label>` (MLX `<version>`)
- host: `<host model>` / `<os>` / `<arch>`
- checkpoint: index sha256 `<sha256>`
- protocol: warmup 1, reps 5, cooldown 2 s, ABBA alternating

| workload | tokens/step | step A ms | step B ms | delta step | tok/s A | tok/s B | delta tok/s | tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| ... | ... | ... | ... | ... | ... | ... | ... | same/differ |

- `<workload>` step spread: A `<min>..<max>` ms, B `<min>..<max>` ms

### Per-operation host time

| op | build A | build B | delta build | encode A | encode B | delta encode | wait A | wait B | delta wait | total A | total B | delta total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ... |

decision: **screening only** - a cross-MLX-version series is not a gate
```

Attach `report.json` next to the comment. State the exact release pair, the
host, and that the batch row has no host-op split; a PR that changes inference
code should pair this with a same-version gate series.

Two readings matter:

- **step delta** answers "did this release move the per-step cost"; direction
  only, because the environment differs by design.
- **token hash** is a within-arm tripwire. Across releases it is expected to
  change: MLX 0.32.5 dispatches some quantized matmuls differently, so a
  cross-version hash mismatch is a parity question, not a benchmark failure.

## CI

No CI job runs the series: it needs Apple Silicon, Metal, the 32 GB checkpoint
and an otherwise quiet GPU. CI can run the portable parser check:

```sh
python3 bench/mlx-versions/summarize.py --selftest
```

The pull-request report is produced by a maintainer on the benchmark host and
attached as described above; do not substitute invented numbers or a same-host
run on a different MLX release.
