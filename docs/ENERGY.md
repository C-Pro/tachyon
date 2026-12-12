# Energy and sustained-performance bench

`bench/energy/energy_bench.py` measures J/token and sustained throughput on a
running server. It is the measurement side of the performance rules in
`CONTRIBUTING.md`; it does not load the model itself.

Two modes:

| mode | what it runs | what it reports |
|---|---|---|
| `energy` (default) | one discarded warmup, then `--reps` streaming requests with a fixed prompt and token cap | J/token per decode window, median and spread over the reps, TTFT and ITL |
| `sustained` | a warmup of `--warmup-s`, then back-to-back requests for `--duration` | throughput retention between the first and last quarter, power per bucket, thermal pressure and the CPU speed limit |

The client timestamps the first and last streamed token. `powermetrics` samples
CPU/GPU/ANE power and thermal pressure at 1 Hz; each sample is treated as
constant over its `elapsed` window, and only the part of that window that
overlaps the request's decode window is integrated. Load and prefill are
excluded from J/token. In energy mode a decode window shorter than 5 s is
reported as `null`: 1 Hz sampling cannot integrate it. Sustained mode sums
shorter request windows and requires at least 5 s of valid energy coverage for
the run summary; its 10 s buckets are above the same floor.

## Requirements

- macOS on Apple Silicon; `powermetrics` is a system tool.
- A server serving the checkpoint on an OpenAI-compatible endpoint
  (`docs/API.md`, `docs/RUN.md`).
- `powermetrics` needs root. The script calls `sudo -n`, so prime the sudo
  timestamp in the same terminal first. This also stops a run from blocking on
  a password prompt:

```sh
sudo -v
```

- A quiet host and the rest of the contract still apply; hold
  `caffeinate -dimsu` for the run. This harness reports `"gate": false` because it checks
  energy and power only, not every item in the gate checklist.

## Start the server

```sh
cd rust
cargo build --release -p tachyon-cli
./target/release/tachyon-cli serve --addr 127.0.0.1:9000
```

Wait for `tachyon serve: ready on http://127.0.0.1:9000/v1`. Keep the server
in one terminal and run the bench in another. The model is loaded once, before
the first request, so no bench request pays for the load.

## Check the harness without a model

```sh
python3 bench/energy/energy_bench.py --self-test
```

This feeds a synthetic `powermetrics` transcript through the parser and checks
the power keys, thermal pressure, elapsed windows, partial-window energy,
coverage rejection and bucket aggregation. It needs no sudo, no server and no
checkpoint.

## Energy mode

```sh
python3 bench/energy/energy_bench.py \
  --base-url http://127.0.0.1:9000/v1 \
  --model qwen4-35b \
  --label qwen4-4bit \
  --max-tokens 512 \
  --reps 5 \
  --quant affine-4bit-g64 \
  --build-profile release \
  --out runs/energy
```

`--max-tokens 512` keeps each decode window above the 5 s integration floor at
the canonical speed. For a shorter model, raise the token cap instead of
lowering the floor. `--reps 5` is the contract minimum. `--cooldown 2` is the
fixed pause between measured reps.

Output:

- `runs/energy/qwen4-4bit-energy.json` - environment, exact command, workload,
  every rep (TTFT, ITL, decode window, energy, J/token), summary and validation;
- `runs/energy/qwen4-4bit-power.ndjson` - one parsed power sample per line;
- `runs/energy/qwen4-4bit-powermetrics.txt` - the raw sampler transcript.

The JSON `env` block records the machine model, chip, OS, RAM, power source,
git revision and dirty bit, Rust and MLX versions, model hash (when supplied)
and quant/build/spec labels. `command.argv` and `command.sampler` are the exact
commands. Pass `--model-sha256`, `--quant`, `--build-profile` and `--spec-mode`
when you want those fields filled; they default to `null`/`unknown` and are
never guessed.

The JSON summary reports `j_per_token`, `j_per_1k_tokens`, the min-max spread,
`decode_tok_s`, TTFT and ITL medians, maximum thermal pressure, the
`pmset -g therm` `CPU_Speed_Limit` before and after, and the swap-out delta.
Reps whose energy is missing carry `energy_reason`.

## Sustained mode

```sh
sudo -v
python3 bench/energy/energy_bench.py \
  --base-url http://127.0.0.1:9000/v1 \
  --model qwen4-35b \
  --label qwen4-4bit-sustained \
  --mode sustained \
  --duration 600 \
  --warmup-s 30 \
  --max-tokens 256 \
  --bucket-s 10 \
  --quant affine-4bit-g64 \
  --build-profile release \
  --out runs/energy
```

The warmup is not counted. The measured phase runs until the wall-clock
deadline; a request already in flight is allowed to finish. The summary reports
`retention_pct` (median decode tok/s of the last quarter divided by the first
quarter), `decode_tok_s` for the whole run, J/token over all measured decode
windows, mean combined power per bucket, maximum thermal pressure and a
`throttled` flag with reasons.

`throttled` is true when retention falls below `--throttle-ratio` (default
`0.90`), when any sample reports `heavy` pressure or above, or when
`CPU_Speed_Limit` is below 100 after the run. These are screening signals, not
automatic gate failures: the contract has the final word.

## Reading the numbers

- `combined_w` is the integrated power source. The parser accepts
  `Combined Power (CPU + GPU + ANE)`, `Package Power` and `SoC Power` from
  `powermetrics`, in that order, and falls back to the sum of the CPU, GPU and
  ANE fields when no combined field exists. `combined_source` names what was
  used. If no combined and no complete component set is present, J/token is
  `null` rather than a fabricated zero.
- A sample is constant over `[t_s - elapsed_s, t_s]`. A request's energy is the
  overlap integral over the decode window, divided by the server-reported
  completion tokens (or streamed chunks when usage is absent). Coverage below
  80% of the window is rejected with `energy_reason`.
- The request text hash is a determinism tripwire for the client. The HTTP API
  does not expose token ids, so this harness records `output_sha256`, not the
  harness `token_hash` from `rust/tachyon-bench`.
- `powermetrics` power is an estimate supplied by macOS. Compare energy numbers
  only under the same machine, workload, quant, power source and thermal state;
  do not compare package power across devices.
- `powermetrics` and this Python client share the SoC with the model, so their
  own draw is inside the package number. At 1 Hz it is small but present; keep
  the client and sampler on the same host as the server.

## Contract alignment

This harness supplies `j_per_token`, `j_per_1k_tokens`, a 1 Hz power/thermal
trace, the exact command and the machine block. It does not replace the
interleaved A/B, quiet-host verification or the 10-minute soak checklist in
`CONTRIBUTING.md`. A run on a busy host is a screening observation and
must be labelled `non-gate`.
