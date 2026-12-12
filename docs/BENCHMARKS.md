# Benchmarks

The published numbers. A row appears here only after the run behind it passed
the rules in `CONTRIBUTING.md` ("Performance claims") and its report was
accepted by the table tool; a throttled, swapped, interrupted or busy-host run
is refused, not footnoted.

## Energy and sustained throughput

Measured with `bench/energy/energy_bench.py` (`docs/ENERGY.md` has the method
and the exact commands). J/token is CPU + GPU + ANE package energy over the
decode window, J per prompt token the same over the prefill window; DRAM is
not included, so both are lower bounds. Compare rows only on the same machine,
quant and power source.

<!-- energy-table:begin -->
No measured rows yet.
<!-- energy-table:end -->

The block above is written by `python3 bench/energy/table.py --update
docs/BENCHMARKS.md REPORT.json ...`; do not edit it by hand. CI checks that the
tool and the block's markers still work, not the numbers: the numbers come from
a Mac, not from CI.
