# pytorch/benchmark (TorchBench)

## Overview
A real-model suite for PyTorch performance-regression monitoring + userbenchmark (dynamo, ddp, cpu, optim, etc.) + machine configuration tools + regression detection and bisection.

## Techniques
- `interleaved-ab-measurement`: `speedup_experiment`: alternates eager and compiled on every iteration ("interleave the runs to handle frequency scaling and load changes"), median. Profiling is a separate run.
- `machine-noise-control`: `machine_config.py`: intel no_turbo, SMT, isolcpus, max C-state, nvidia-smi application clock settings, a query of 8 throttle reasons.
- `sync-wallclock-latency`: `get_latencies`: time_ns between synchronizations after warm-up.
- `commit-bisection-regression`: 7% threshold, `bisection.py` bisection (aligning the dates of dependent repositories).

## Use in training
For optimization comparisons: alternate within the same process + record throttle reasons + bisect on regression.

## Sources
- https://github.com/pytorch/benchmark/blob/1b11265ba1eda66ac90330649a48c569693eee07/userbenchmark/dynamo/dynamobench/common.py
- https://github.com/pytorch/benchmark/blob/1b11265ba1eda66ac90330649a48c569693eee07/torchbenchmark/util/machine_config.py
- https://github.com/pytorch/benchmark/blob/1b11265ba1eda66ac90330649a48c569693eee07/torchbenchmark/util/experiment/metrics.py
- https://github.com/pytorch/benchmark/blob/1b11265ba1eda66ac90330649a48c569693eee07/bisection.py
