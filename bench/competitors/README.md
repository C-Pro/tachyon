# Engine comparison benches

| file | what it does |
|---|---|
| `http_bench.py` | OpenAI-compatible client bench against one running server; `--arms sweep` runs the concurrency sweep (c = 1, 2, 4, 8) |
| `sweep_arms.py` | starts several engines one after the other and interleaves rounds in rotated order (this page) |
| `mlx_lm_server.py` | `mlx_lm.server` with the Qwen4 checkpoint patch of `mlx_lm_speed.py` |
| `mlx_lm_speed.py` | in-process mlx-lm speed on the canonical Qwen4 workload |
| `arms.qwen4.json`, `arms.qwen4-llamacpp.json` | arm files for the real runs below |
| `stub_server.py`, `test_*.py` | stub engine and tests; no model, no GPU |

```bash
python3 -m unittest discover -s bench/competitors -p 'test_*.py' -v
```

## One engine: `http_bench.py --arms sweep`

```bash
python3 bench/competitors/http_bench.py --base-url http://127.0.0.1:9000/v1 \
  --model qwen4-35b --label tachyon --out OUT --arms sweep --server-pid PID
```

One prompt and one completion budget at each level of `--concurrency`
(default 1,2,4,8), `--sweep-reps` measured rounds after one warmup pass per
level, levels rotated between rounds. Per level it reports aggregate tok/s,
TTFT and ITL p50/p99, peak RSS (with `--server-pid`) and the swap-out delta,
to `OUT/<label>.json` and `OUT/<label>.md`. Rounds with a failed or
truncated request or more than 256 MiB of swap-outs are marked invalid and
left out of the median. The module docstring has the details and limits.

## Several engines: `sweep_arms.py`

Two engines cannot share a process, and two copies of the 20 GB checkpoint do
not fit in memory together, so "both arms in one process, interleaved A B A B"
(`CONTRIBUTING.md`, "Performance claims") becomes: one engine process at a
time, one round per start, the order of the arms rotating. For every round
and arm the driver

1. runs `tools/bench-guard.sh check` and refuses (exit 3) when another model
   process or the model lock is in the way, or free memory is below
   `--plan-mb`;
2. refuses when the arm's port already answers (a stray server would be
   measured as the arm);
3. starts the arm's launch command in its own process group and polls
   `base_url + ready_path` until it answers (fails at once when the process
   exits, or after `ready_timeout_s`);
4. sends one 1-token chat request, so an engine that loads on first use has
   loaded (`prime`);
5. runs `http_bench.py --arms sweep --sweep-reps 1` against it, with the same
   `--nonce-seed`, so every arm gets byte-identical prompts in a given round;
6. stops the process group (SIGTERM, SIGKILL after `stop_grace_s`) and checks
   the port is closed before the next arm starts.

The order is `A B`, `B A`, `B A`, `A B`, ... (two arms), and a rotation plus a
reversal for more arms (`rotation_order`): over `2 * arms` rounds every arm
sits in every position equally often. The levels rotate too. The report says
when the rounds do not balance the positions.

`--rounds` is the repetition count: even, default 6, at least 6 because
`CONTRIBUTING.md` asks for the median and spread over at least 5 repetitions
(`--allow-short` is for smoke tests and marks the report as not a claim).
Output: `OUT/<label>.json` (rows of every round, per-level summary per arm,
guard modes, order, outputs equal to the first arm's), `OUT/<label>.md` (one
table per level, arms side by side with the ratio to the first arm, notes on
invalid rounds), `OUT/rounds/` (the `http_bench` output of every round) and
`OUT/logs/` (every engine's output). Exit codes: 0 done, 2 usage, 3 the guard
refused, 4 an arm failed to start, answer or finish a round (the partial
report is still written), 130 interrupted.

Run the whole sweep under the guard wrapper, so one model lock covers all arms
and swap-outs past 256 MiB over the whole run are reported:

```bash
export TACHYON_CLI="$PWD/rust/target/release/tachyon-cli"   # release build
export TACHYON_QWEN4_DIR=...        # the MLX 4-bit Qwen4-35B-A3B checkpoint
export MLX_LM_PYTHON=...            # python with an mlx-lm dev build that has qwen4_exp
export OMLX_MODEL_DIR=...           # a directory holding a `qwen4-35b` link to the checkpoint
export OMLX_BASE_PATH=...           # an empty directory for oMLX state
GUARD_TAG=engine-sweep caffeinate -i tools/bench-guard.sh \
  python3 bench/competitors/sweep_arms.py --arms bench/competitors/arms.qwen4.json \
  --out OUT --label qwen4-engines --rounds 6 --concurrency 1,2,4,8 \
  --sweep-tokens 256 --plan-mb 24000
```

Nothing else may use the GPU or hold a model while it runs: stop servers, the
on-demand backend and other benches first. Expect 40 to 60 minutes for three
arms and six rounds (each round loads the model, warms every level once and
measures it once; a server that serves one request at a time needs the most
time at c = 8). Report the machine, the exact command, the versions of every
engine (`tachyon-cli --version` and the commit, `pip show mlx-lm`, `omlx --version`) and the
MLX version with the table. Read the table per level and compare medians only
when the valid-round counts match and no arm shows short requests; ITL is
per streamed chunk, so compare it only where the `chunks/token` column is
about 1.

### Baselines and which ones apply

The issue asks for mlx-lm and llama.cpp at least, and other MLX servers where
they run the same model. What each arm needs to run the same model:

| arm | runs the same weights | needs | in the arm files |
|---|---|---|---|
| tachyon | yes | a release build of `tachyon-cli` | both |
| mlx-lm | yes, the MLX checkpoint | a dev build with `qwen4_exp` (a released build without the architecture cannot load it) and `mlx_lm_server.py` for the checkpoint patch | both |
| oMLX | yes, the same checkpoint read from its model directory | `omlx serve`, started with a fresh base path so earlier state does not carry over | `arms.qwen4.json` |
| other MLX servers (vllm-metal, SGLang MLX, LM Studio's mlx-engine) | yes if they support the architecture | a launch command and a port: add an arm | add by hand |
| llama.cpp | no: a GGUF conversion with another quantization (Q4_K_M is a different scheme from MLX affine 4-bit, group 64) | a `llama-server` build that includes the Qwen4 architecture (builds from before its support cannot load it; check `llama-server --version` against the release notes) and a Qwen4 GGUF that fits next to nothing else in memory | `arms.qwen4-llamacpp.json` |

llama.cpp is a baseline for the same model family and the same prompts, not
for the same bytes: token streams differ, so the "outputs equal" line of the
report reads 0 for it, and its numbers say what a llama.cpp user gets for
this model, not what the kernels alone do. Use `arms.qwen4-llamacpp.json` once
a build and a GGUF exist:

```bash
export QWEN4_GGUF=...               # the Qwen4 GGUF
GUARD_TAG=engine-sweep caffeinate -i tools/bench-guard.sh \
  python3 bench/competitors/sweep_arms.py --arms bench/competitors/arms.qwen4-llamacpp.json \
  --out OUT --label qwen4-llamacpp --rounds 6 --sweep-tokens 256 --plan-mb 40000
```

`--dry-run` prints the schedule and every launch command without starting
anything.

### What is not checked

- The guard script's `check` mode is part of the shared bench preflight. A
  checkout whose `tools/bench-guard.sh` has no `check` mode gets only the
  start-of-run check of its wrapper; the report records `start-only` and says
  so. The unit tests use a stub guard, so they never depend on, or touch, the
  host's model lock.
- Timing is client side, on one host, once: nothing here is a baseline until
  somebody runs the commands above.
