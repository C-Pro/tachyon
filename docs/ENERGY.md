# Energy and sustained-performance bench

`bench/energy/energy_bench.py` measures J/token and sustained throughput on a
running server. It is the measurement side of the performance rules in
`CONTRIBUTING.md`; it does not load the model itself.

Two modes:

| mode | what it runs | what it reports |
|---|---|---|
| `energy` (default) | one discarded warmup, then `--reps` streaming requests with a fixed prompt and token cap | J/token per decode window, median and spread over the reps, TTFT and ITL |
| `sustained` | a warmup of `--warmup-s`, then back-to-back requests for `--duration` | throughput retention between the first and last quarter, time to settle, power per bucket, thermal pressure and the CPU speed limit |

The client timestamps the first and last streamed token. `powermetrics` samples
CPU/GPU/ANE power and thermal pressure every `--interval-ms` (200 by default);
each sample is treated as constant over its `elapsed` window, and only the part
of that window that overlaps the request's decode window is integrated, in
proportion to the overlap. Load and prefill are excluded from the decode
J/token; prefill has its own number (see "Prefill energy").

The two samples at the edges of a decode window also contain the idle or
prefill power next to it, which the proportional split cannot undo. With a 30 W
decode burst on a 10 W floor that under-counts a 5 s window by about 8% at
1 Hz and by under 2% at 200 ms (the self-test checks both numbers), so the
default samples faster instead of correcting after the fact. The request clock
and the sampler's arrival clock are both `time.monotonic()`; the pipe latency
between powermetrics and the harness is not calibrated and shifts the edges by
a few milliseconds at most.

In energy mode a decode window shorter than 5 s is reported as `null`. Sustained
mode sums shorter request windows and requires at least 5 s of valid energy
coverage for the run summary; its 10 s buckets are above the same floor.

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

- A quiet host and the rest of the contract still apply; run the bench as
  `caffeinate -i python3 bench/energy/energy_bench.py ...` so the host stays
  awake only while it runs. This harness reports `"gate": false` because it
  checks energy and power only, not every item in the gate checklist.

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
the power keys, thermal pressure, GPU residency, elapsed windows, partial-window
energy and its edge error at 1 Hz and 200 ms, coverage rejection, bucket
aggregation, the validity rules, time to settle, argv redaction and that the
sampler shuts down a child that ignores SIGINT and SIGTERM. The end-to-end exit
paths (interrupt, throttle, swap, short answers, prefill, busy host, the table
tool) run against a stub sampler, client and host probe; no `top`, `ioreg`,
`lsof` or `tools/bench-guard.sh` runs in them and no model lock is read:

```sh
python3 -m unittest discover -s bench/energy -p 'test_*.py'
```

Neither needs sudo, a server or a checkpoint. They show that the harness logic
is consistent with the documented `powermetrics` text format, not that it
matches a real `powermetrics` run on your machine; check the first real run's
`*-powermetrics.txt` against `*-power.ndjson`.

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

The default prompt asks for a long essay, and `--max-tokens 512` keeps each
decode window above the 5 s integration floor at the canonical speed. The API
cannot suppress the end-of-sequence token, so a model that stops by itself
early gives a short window: that rep gets `energy_reason` naming the early
stop, and a run without a single valid rep is marked invalid and exits with
code 3. Use a prompt that asks for a longer answer or raise the token cap
instead of lowering the floor. `--reps 5` is the contract minimum.
`--cooldown 2` is the fixed pause between measured reps.

Output:

- `runs/energy/qwen4-4bit-energy.json` - environment, exact command, workload,
  every rep (TTFT, ITL, decode window, energy, J/token), summary and validation;
- `runs/energy/qwen4-4bit-power.ndjson` - one parsed power sample per line;
- `runs/energy/qwen4-4bit-powermetrics.txt` - the raw sampler transcript.

The JSON `env` block records the machine model, chip, OS, RAM, power source,
git revision and dirty bit, Rust and MLX versions, model hash (when supplied)
and quant/build/spec labels. `command.argv` and `command.sampler` are the exact
commands, with the value of `--api-key` replaced by `REDACTED`. Pass `--model-sha256`, `--quant`, `--build-profile` and `--spec-mode`
when you want those fields filled; they default to `null`/`unknown` and are
never guessed.

The JSON summary reports `j_per_token`, `j_per_1k_tokens`, the min-max spread,
`decode_tok_s`, TTFT and ITL medians, maximum thermal pressure, the
`pmset -g therm` `CPU_Speed_Limit` before and after, and the swap-out delta.
Reps whose energy is missing carry `energy_reason`. `summary.prefill` and
`prefill_reps` hold the prefill phase.

## Prefill energy

After the decode phase (both modes) the harness sends requests with a long
prompt and `max_tokens` 1: `--prefill-tokens` (default 4096) tokens of fixed
filler text, each request led by a different line so a prefix cache cannot
answer it. The first request sizes the prompt from the server's own
`prompt_tokens` count. The prefill window is the request start to the first
streamed token; its energy is integrated like a decode window, with the same
80% power-coverage rule. One 4k prefill lasts well under the 5 s floor and
about as long as a few 200 ms samples, so requests repeat until their windows
add up to `--prefill-min-window-s` (default 10 s, at most 40 requests) and J
per prompt token is the sum of the energy over the sum of the prompt tokens:
`summary.prefill.j_per_prompt_token` and `j_per_1k_prompt_tokens`, next to the
`prefill_tok_s` median.

The window includes the HTTP round trip and the tokenizer, a small share of a
multi-second prefill and nothing like it for a short one, which is why short
prompts are not measured this way. The server must return `usage.prompt_tokens`
(Tachyon's streaming API does); without it the run is invalid. `--prefill-tokens
0` skips the phase and the table tool then publishes decode energy only.

## Valid and invalid runs

`validation.valid` is false, with the reasons in `validation.invalid_reasons`,
when any of these holds. The numbers stay in the file for diagnosis, but an
invalid run is not averaged into a result, a table or a comparison:

- more than 256 MiB was swapped out during the run (`CONTRIBUTING.md`), or the
  swap-outs could not be read (`validation.quiet_host` is the same test);
- the thermal pressure left `nominal` at any sample, or was not reported;
- `CPU_Speed_Limit` was below 100 before or after the run;
- sustained mode: throughput retention fell below `--throttle-ratio`;
- no rep (energy mode) or no 5 s of energy coverage (sustained mode) produced
  a J/token;
- the prefill phase did not produce an energy window of `--prefill-min-window-s`
  (unless `--prefill-tokens 0`);
- the host was busy (below);
- the run was interrupted.

The exit code is 0 for a valid run, 3 for an invalid one and 130 for an
interrupted one. Ctrl-C and SIGTERM stop `powermetrics`, then write the report
with the reps finished so far, `validation.complete` false and
`validation.interrupted` set.

### Busy host

`bench/energy/host.py` checks for other load, because package energy includes
everything that runs on the SoC. Before the first request, every 30 s during the
run and once after it:

- `tools/bench-guard.sh check --json --allow-port <server port>`, the shared
  bench preflight: another model process, a held model lock, memory. A checkout
  whose script has no `check` mode records `guard.mode: "unavailable"` and
  relies on the next two checks.
- GPU device utilization (`ioreg`), read three times before the first request,
  while the server is idle: above 10% is somebody else's. Read twice after the
  run.
- CPU use of every process outside this harness, the server (found by the port
  it listens on) and their children, from `top`'s second sample: more than 50%
  of one core in total is busy (`--max-foreign-cpu`). This one is a judgement,
  not a measured limit: half a core is a few watts at most against a decode at
  tens of watts, below the spread between repetitions; a Spotlight or backup
  job above it does move the number. The largest sample and the three top
  commands go to `validation.host`, with the limits.

A busy host at the start refuses the run: exit 3, nothing sent, nothing
sampled. `--allow-busy` runs anyway and records the reasons as invalid reasons.
Load that appears during the run, or is still there at the end, makes the run
invalid. `--no-host-check` skips all of it and is recorded as an invalid reason
too. `validation.quiet_host` is true only with no swap-outs past the limit and
no busy-host reason. The checks do not need sudo. Load below the thresholds, a
process that starts and ends between two 30 s samples, and power drawn by a
display or a charger are not seen; keep the machine otherwise idle.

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
quarter), `settle_s`, `decode_tok_s` for the whole run, J/token over all
measured decode windows, mean combined power per bucket, maximum thermal
pressure and a `throttled` flag with reasons.

`settle_s` is the start of the first 10 s bucket after which the throughput
stays within 5% of its final level (the median of the last quarter), in seconds
from the start of the measured phase; it is `null` with fewer than four
buckets. `throttled` is true when retention falls below `--throttle-ratio`
(default `0.90`), when any sample reports `heavy` pressure or above, or when
`CPU_Speed_Limit` is below 100 after the run. A throttled run is invalid (see
above); the contract has the final word on everything else.

The prefill phase runs after the measured phase and does not count toward
retention, settle time or the sustained J/token.

### The ten-minute run

This is the run for the published table. It needs a Mac on mains power, the
checkpoint, `sudo` for `powermetrics` and about 17 minutes: the server's load
(not counted), 30 s warmup, 600 s measured, the prefill phase (a few tens of
seconds) and the end checks. In one terminal, from the repository root:

```sh
cd rust && cargo build --release -p tachyon-cli && cd ..
rust/target/release/tachyon-cli serve --addr 127.0.0.1:9000   # waits until ready
```

and in another, with nothing else running:

```sh
sudo -v
caffeinate -i python3 bench/energy/energy_bench.py \
  --base-url http://127.0.0.1:9000/v1 --model qwen4-35b \
  --label qwen4-4bit-sustained --mode sustained --duration 600 --warmup-s 30 \
  --max-tokens 256 --bucket-s 10 --prefill-tokens 4096 \
  --quant affine-4bit-g64 --build-profile release --out runs/energy
python3 bench/energy/energy_bench.py --base-url http://127.0.0.1:9000/v1 \
  --label qwen4-4bit --mode energy --reps 5 --max-tokens 512 \
  --quant affine-4bit-g64 --build-profile release --out runs/energy
```

(`sudo -v` caches the password for the sampler; the second command is the
five-repetition decode run, about two minutes.) Add `--model-sha256` with the
checkpoint hash. Exit code 0 on both means a valid run.

## Publishing a run

`bench/energy/table.py` turns reports into the energy rows of
`docs/BENCHMARKS.md`:

```sh
python3 bench/energy/table.py runs/energy/qwen4-4bit-energy.json \
  runs/energy/qwen4-4bit-sustained-energy.json          # print the rows
python3 bench/energy/table.py --update docs/BENCHMARKS.md \
  runs/energy/qwen4-4bit-energy.json runs/energy/qwen4-4bit-sustained-energy.json
```

It refuses (exit 3, page untouched) any report that is invalid, interrupted,
without busy-host checks, without decode energy, with fewer than 5 valid
repetitions (energy mode) or under 600 s measured (sustained mode), without
prefill energy when prefill ran, or without MLX version and `--quant`. A row has
the machine, MLX version, quant, decode tok/s, J/token with the spread, J per
1k prompt tokens, retention and settle time, and the command with `--out`,
`--base-url` and `--api-key` removed; no path, host name or date. Commit the
rows, not the reports (they hold the machine's paths and the run date). The
soak harness (`harness/soak`) keeps its own `energy` block and does not read
these reports; the table is where the energy numbers are published.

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
- Combined Power is CPU + GPU + ANE. DRAM and the rest of the SoC are not in
  it, and decode is memory-bound, so J/token is a lower bound on the energy the
  machine used. The parser stores a `DRAM Power` line when `powermetrics`
  prints one, but it is not added.
- `powermetrics` power is an estimate supplied by macOS. Compare energy numbers
  only under the same machine, workload, quant, power source and thermal state;
  do not compare package power across devices.
- `powermetrics` and this Python client share the SoC with the model, so their
  own draw is inside the package number. It is small but present, and a shorter
  `--interval-ms` raises it a little; keep the client and sampler on the same
  host as the server.

## Contract alignment

This harness supplies `j_per_token`, `j_per_1k_tokens`, a power/thermal
trace at `--interval-ms`, the exact command and the machine block. It does not replace the
interleaved A/B, quiet-host verification or the 10-minute soak checklist in
`CONTRIBUTING.md`. A run on a busy host is a screening observation and
must be labelled `non-gate`.
