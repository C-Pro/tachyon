# Quality and soak gates

`harness/quality` scores a served model on long-context KV drift, RULER-style
retrieval, and task deltas. `harness/soak` scores a sustained run on latency,
memory, thermal validity and energy. Both write one JSON report and one
Markdown summary.

The harnesses never load a checkpoint. A child process owns the model and
answers a newline-delimited JSON protocol. `harness/quality/runner.py` is the
in-tree child: it drives an OpenAI-compatible `tachyon-cli serve` endpoint and
a reference endpoint. A report is a gate only when the run was real: the child
reports a checkpoint SHA-256, a real backend, applied MLX limits, and the host
was quiet. A dry-run or fixture report is schema evidence and never a
published number.

## Reports

| report | schema | Markdown |
|---|---|---|
| quality | `harness/quality/schema.json` (`tachyon-quality/1`) | `--markdown`, or `<out>.md` when `--out` is set |
| soak | `harness/soak/schema.json` (`tachyon-soak/1`) | same |

The JSON report is the source of truth. Markdown repeats its rows, and a
simulated report is labelled `SIMULATED` in both. `--validate PATH` checks a
saved JSON report without running anything.

## Gates and tolerances

Quality:

| gate | rule |
|---|---|
| KLD | mean KL at each context is at or below `threshold_64k * context / 65536`; default `0.02` nats/token at 64k for q8 KV, `0.04` for the per-model q4 audit |
| KLD prompt | the server-reported prompt length is within 5% of the context label, and candidate and reference reported the same count |
| KLD support | at most `--kld-max-dropped-fraction` (default 0.25) of the compared positions lack a shared top-k support |
| RULER | per-task accuracy drop from the baseline is at most `--max-drop-points` (default 2.0 points) at every context |
| tasks | GSM8K and C-Eval score drop from the baseline is at most `--task-max-drop-points` (default 2.0 points) |
| baselines | every RULER and task row has a baseline; a missing one fails the gate and keeps `gate` false |
| determinism | each canary request, repeated `--determinism-repeats` times (default 2) per context, gives one token hash |
| finite metrics | no NaN or infinity anywhere |
| host guard | the shared guard passed before the run and no swap-outs were sampled during it; `--force` overrides a refusal but is recorded and cannot pass a gate |

Soak:

| gate | rule |
|---|---|
| swap | zero new swap-outs and no increase in swap bytes during the run |
| wired growth | last-bucket wired memory is at most 2% above the first |
| latency | last-minute ITL p99 is at most 1.2x the first-minute p99 |
| thermal | no sample at or below `--min-speed-limit` or at `--thermal-serious-level` |
| determinism | one token hash across all buckets |
| completeness | exactly `ceil(duration / bucket)` buckets, each with generated tokens |
| energy | wall J/token was measured; waive only with `--no-require-energy` |
| host guard | the shared guard passed before the run and no swap-outs were sampled during it; `--force` overrides a refusal but is recorded and cannot pass a gate |

The host guard allows the server under test: the harness passes the port in
the runner command's `--base-url` (or each `--server-port`) to the guard, and
the memory plan defaults to 0 because the harness loads no model. Without
`--force`, a run against a quiet host with one server up can set `gate`.

Baselines are prior `tachyon-quality/1` reports for the same tasks, from
`--baseline`. A task or RULER row without a baseline still records its score,
but it fails its comparison and `gate` stays false.

## Dry run (no model)

These run in CI and prove the schema, scoring and protocol paths:

```bash
python3 harness/quality/run.py --dry-run --out quality.json
python3 harness/soak/run.py --dry-run --out soak.json
```

Both also write `quality.md` and `soak.md`. The reports say `"simulated":
true`, `"gate": false`, and Markdown starts with `SIMULATED`. Do not quote
their numbers as model quality.

## Real model

Run the reference and the candidate one after the other, never together: each
holds a full copy of the checkpoint, and two parallel loads of a 32 GB model
can exhaust the machine. The reference for KLD is the fp16-KV implementation
(MLX `mlx_lm` serves the same checkpoint over `/v1/completions`). Keep the
candidate and reference on the same checkpoint and tokenizer.

1. Reference pass. Serve the reference, record what KLD needs (top-5 logprobs
   per generated position, the prompt token count and a hash of the prompt) to
   a file, then stop the server:

```bash
.venv/bin/mlx_lm.server --model "$TACHYON_QWEN4_DIR" --port 8000
python3 harness/quality/runner.py --record-reference kld-ref.json \
  --reference-url http://127.0.0.1:8000 --contexts 16384,32768,65536 \
  --kld-samples 8 --seed 1234 --tokenizer "$TACHYON_QWEN4_DIR"
# stop mlx_lm.server before the next step
```

2. Candidate pass. Serve the candidate alone and compare it with the file:

```bash
MLX_MAX_MB_PER_BUFFER=2048 rust/target/release/tachyon-cli serve \
  --model "$TACHYON_QWEN4_DIR" --addr 127.0.0.1:9000 --backend mlx
python3 harness/quality/run.py \
  --runner-cmd "python3 harness/quality/runner.py \
    --base-url http://127.0.0.1:9000 \
    --reference-file kld-ref.json \
    --model-dir $TACHYON_QWEN4_DIR --backend mlx --limits-applied \
    --tokenizer $TACHYON_QWEN4_DIR --task-data bench/data" \
  --baseline quality-previous.json \
  --contexts 16384,32768,65536 --ruler-tasks smoke --ruler-n 20 \
  --tasks gsm8k ceval --task-n 64 --seed 1234 \
  --out quality.json
```

Pass the same `--tokenizer` setting and `--seed` in both passes; the candidate
pass refuses a reference keyed differently, recorded with another seed, built
from a different prompt, or whose prompt token count differs from the one the
candidate saw. `--kv-quant` must match the KV mode the served candidate runs
with (`--served-kv-quant` on the runner, default `q8`); the runner cannot
change it and refuses a different value.

The runner hashes the checkpoint shards in `--model-dir`; pass
`--model-sha256` when the launcher already holds the digest. Nothing checks
that the served model is that directory, so the report lists `env.model`,
`env.model_sha256`, `env.limits_applied` and `config.kv_quant` under
`env.self_attested`: they are the runner's word, not a measurement. It requires
`--task-data DIR` with `gsm8k.jsonl` and `ceval.jsonl`; each line is
`{"prompt": "...", "answer": "..."}`. GSM8K answers may end in
`#### <number>`; C-Eval answers are `A`-`D`. Bring the dataset; the harness
does not download or invent one.

The soak harness uses the same runner:

```bash
python3 harness/soak/run.py \
  --runner-cmd "python3 harness/quality/runner.py \
    --base-url http://127.0.0.1:9000 \
    --model-dir $TACHYON_QWEN4_DIR --backend mlx --limits-applied" \
  --duration-s 600 --bucket-s 10 --concurrency 8 \
  --out soak.json
```

The runner reports no wall meter reading (`wall_watts` is null), so leave
`--require-energy` on only when a separate meter fills that field; otherwise
use `--no-require-energy` and do not claim J/token.

## What the runner measures

- **KLD** compares the candidate's top-k next-token distributions with the
  reference file at up to `--kld-samples` generated positions of one prompt per
  context. Each position renormalizes the top-5 support shared by both sides
  and returns `KL(reference || candidate)`. This is an approximation of the
  full-vocabulary KLD (the served API exposes top-k logprobs, not the full
  vocabulary; a full-vocab KLD needs an engine-side logits dump, which is not
  part of this path). A position with fewer than two shared tokens cannot be
  scored; it is counted in `dropped`, not hidden, and the `KLD support` gate
  bounds it. The first position where the greedy tokens differ is scored (both
  sides saw the same prefix) and recorded as `diverged_at`; later positions are
  not comparable and end the list. `n` counts consecutive positions of one
  prompt, so they are correlated and `ci95` understates the uncertainty.
- **RULER** builds deterministic NIAH-style prompts for the smoke and full
  task names (`niah_single_*`, `niah_multikey_*`, `niah_multivalue`,
  `niah_multiquery`, `vt`, `cwe`, `fwe`, `qa_*`) and scores exact answers.
  Each task name seeds its own prompt (a stable hash of the name), so the
  `_1`/`_2`/`_3` variants are different examples. Unknown names are refused
  instead of guessing a score. `--tokenizer DIR`
  builds the prompt from token ids near the requested length and lets KLD key
  both sides by token id; without it the prompt is approximate character
  length and a gate should not be claimed.
- **tasks** run the selected JSONL rows with the requested number of shots,
  temperature 0, and exact numeric or letter scoring. Generation stops at the
  few-shot delimiter (`\nQuestion:`), and a GSM8K answer is the number after
  the first `####`.
- **soak** issues concurrent streaming completions and records TTFT, inter-token
  gaps, tokens, swap-outs and wired memory per bucket. `wall_watts` is null
  unless the endpoint reports it.

## Determinism

`--seed` is in the report config and in every quality request. Determinism
means the same request repeated gives the same token hash. For each context
the harness asks the runner to repeat one canary request (the KLD prompt,
greedy) `--determinism-repeats` times; the report keeps one hash group per
canary under `determinism.groups` and the gate needs every group to hold a
single hash. Hashes of different prompts, RULER trials or tasks are never
compared with each other. The soak must produce one hash across all buckets
(same prompt every time). A differing hash is a failed gate, not a warning.

## Opting in to a large model

`TACHYON_RUN_QWEN4=1` or a runner command naming `qwen4` is refused by default
because the checkpoint is large. To run it deliberately, pass
`--allow-large-model` and set `TACHYON_RUN_QWEN4=1`; both are required. The
gate still needs a quiet host, applied limits and a real checkpoint SHA-256.
Long-context Qwen4 rows stay blocked while the indexer budget is below the
requested context; record that as blocked, not as a pass.

## Release checklist

For every model family a release claims:

1. Serve the exact checkpoint with `tachyon-cli serve`.
2. Run `harness/quality/run.py` with the reference endpoint, tokenizer, task
   data and the previous release report as `--baseline`.
3. Run `harness/soak/run.py` for the full 600 s on the same host.
4. Attach the JSON and Markdown reports to the release review. A report with
   `"gate": false` or `"simulated": true` is not a quality claim.
5. If a family or context length is blocked (for example by the indexer
   budget), state that in the review instead of substituting a dry-run number.

CI runs only the dry-run and fixture tests:
`python -m unittest discover -s harness/quality/tests -p 'test_*.py'` and the
same for `harness/soak/tests`.
