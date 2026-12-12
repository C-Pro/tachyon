# Adding a model family

A model family is one entry in the registry at
`rust/tachyon-model/src/family.rs` plus the per-family module that fills it.
An entry in `FAMILIES` is what puts a family under the shared contract test
(`rust/tachyon-model/tests/family.rs`): it renders that family's template
cases and compares its golden logits against the reference capture. The test
fails when an `Architecture` variant has no entry, but it does not wire the
family into serving; the checklist below lists every place that does.

## What a family brings

| Piece | Where |
| --- | --- |
| Architecture names | `Architecture` in `rust/tachyon-core/src/architecture.rs` |
| Config parser | the family's `Config::from_json_str`, adapted in `src/<family>/family.rs` |
| Loader | the family's `Model`, adapted to `ParityModel` in `src/<family>/family.rs` |
| Chat renderer | `src/<family>/template.rs` (or `chat_template.rs` for Qwen-shape families) |
| Golden files | `src/<family>/golden/`: `config.json`, `template_cases.json`, `logits.json` |
| Registry entry | `src/<family>/family.rs` `FAMILY` |

The registry entry names the environment variables, the default checkpoint
directory, the golden directory and the tolerances. Architecture names stay
in `tachyon-core` because the CLI, server and desktop reject unknown
checkpoints before any weights are read; the registry keys off the same
`Architecture` value.

## Checklist

1. Add the `Architecture` variant to `rust/tachyon-core/src/architecture.rs`
   with its `names()` aliases and `id()`, and to `Architecture::ALL`. Add it
   to the backend lists `MLX` and, when the portable, torch or mesh backends
   serve it, `QWEN4` (`identify` looks names up in `MLX`, so a family missing
   there is never recognized). A checkpoint's `config.json` `architectures`
   list must match one family only; `model_type` is not a fallback.
2. Parse the config and return `Geometry` (vocab, hidden, layers, experts,
   top-k, EOS ids). Reject variants the graph does not implement.
3. Implement `ParityModel` for the loaded model: `prefill` returns every row
   of a fresh prefill, `step` returns the last row after one token, `bits`
   reports the load precision.
4. Point the registry's `render` at the family's renderer and
   `template` at the right `TemplateFamily`.
5. Append the family's `FAMILY` to `FAMILIES` in
   `rust/tachyon-model/src/family.rs`.
6. Add the match arm for the new variant where `serve` picks a loader
   (`load_backend` in `rust/tachyon-cli/src/main.rs`) and, if the desktop
   app should list it, the arms in `rust/tachyon-desktop/src/caches.rs`
   (which cache checkpoints count as usable); the compiler flags the
   exhaustive matches, and `rust/tachyon-desktop/src/catalog.rs` follows the
   core lists from step 1.
7. Capture the three golden files (commands below).
8. Run `cargo test -p tachyon-model --test family`; the template and config
   cases run without a checkpoint.

## Capturing the goldens

Qwen4 (the bench capture is the oracle; the family script keeps its top-64
rows and full-row logsumexp):

```sh
.venv/bin/python rust/tachyon-bench/golden/capture.py \
  --model ~/.cache/qwen4-35b --out rust/tachyon-bench/golden
.venv/bin/python rust/tachyon-model/src/qwen4/golden/logits.py \
  rust/tachyon-bench/golden rust/tachyon-model/src/qwen4/golden/logits.json
.venv/bin/python rust/tachyon-model/src/qwen4/golden/template_cases.py \
  ~/.cache/qwen4-35b rust/tachyon-model/src/qwen4/golden/template_cases.json
```

ZAYA (HF transformers, torch, bf16):

```sh
.venv/bin/python rust/tachyon-model/src/zaya/golden/capture.py \
  --model ~/.cache/zaya1.5-8b-diffusion --out rust/tachyon-model/src/zaya/golden
.venv/bin/python rust/tachyon-model/src/zaya/golden/logits.py
.venv/bin/python rust/tachyon-model/src/zaya/golden/template_cases.py \
  ~/.cache/zaya1.5-8b-diffusion rust/tachyon-model/src/zaya/golden/template_cases.json
```

`config.json` is the reference checkpoint's own file, copied into
`golden/` (Qwen4 keeps it as `qwen4_35b_config.json`). The template cases are generated with the checkpoint's
`apply_chat_template` and stored with the messages, tools, kwargs and the
exact text; add cases by editing the script, never the JSON.

## Golden formats

`template_cases.json` is an array of
`{name, messages, tools, kwargs, text}`. The shared test renders each case
with the family's `ChatTemplate` and requires byte equality.

`logits.json` is the common capture shape:

```json
{
  "prompt_ids": [ ... ],
  "logits_ids": [ ... ],
  "rows": [{"pos": 0, "ids": [ ... ], "logits": [ ... ], "logsumexp": 0.0}],
  "tokens": [ ... ]
}
```

- `prompt_ids` starts the greedy run; `logits_ids` is its prefix the rows
  were captured on.
- `rows[].pos` indexes a row of the prefill of `logits_ids`; `ids` and
  `logits` are the reference's top-k for that row, best first.
- `tokens` are the reference's teacher-forced greedy continuation.

## Tolerances

The shared test gates the argmax (one of the golden top-k ids within
`argmax_margin` of the reference top-1), the top-k logit drift when the
reference has a measured bound, and the teacher-forced greedy agreement.
`Tolerances` in `src/<family>/family.rs` holds the values; `docs/ZAYA.md`
records the measurements they come from.

| family | load | argmax margin | greedy | top-k logit drift |
| --- | --- | ---: | ---: | ---: |
| Qwen4 | 4-bit affine checkpoint (the oracle) | 0.0 | 1.0 | <= 1e-3 |
| ZAYA | bf16 | 0.0 | 1.0 | logged, not gated |
| ZAYA | 8-bit | 0.5 | >= 0.9 | logged, not gated |
| ZAYA | 4-bit | 1.5 | >= 0.75 | logged, not gated |

ZAYA also records a minimum expert agreement (>= 0.98 bf16, >= 0.95 8-bit,
>= 0.85 4-bit) in `Tolerances`. The shared test has no routing hook and does
not check it; `src/zaya/tests.rs` gates it from the same values.

The Qwen4 capture and the Rust graph agree exactly on every row; the 1e-3
bound is the one the existing parity test uses, not slack added here. ZAYA's
reference is torch bf16, so its top-k logits are logged without a bound while
the argmax and greedy gates decide parity.

## Running the shared test

```sh
cargo test -p tachyon-model --test family
TACHYON_RUN_QWEN4=1 cargo test --release -p tachyon-model --test family -- --test-threads=1 --nocapture
TACHYON_RUN_ZAYA=1 cargo test --release -p tachyon-model --test family -- --test-threads=1 --nocapture
```

The checkpoint tests load 32 GB (Qwen4) or 19 GB (ZAYA): one process at a
time, and `TACHYON_QWEN4_DIR` / `TACHYON_ZAYA_DIR` select another checkpoint
directory. Without the variable the family is skipped with a note; with
`TACHYON_RUN_*=1` set, a missing checkpoint or loader fails the test.
