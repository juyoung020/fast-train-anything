# andikleen/pmu-tools

## Overview
Intel perf event dictionary (jevents/ocperf) + toplev (TMA hierarchical analysis). Per-generation ratio files (snb~ptl, spr/gnr server, adl separate P/E cores).

## Techniques
- `topdown-microarch-analysis`: level 1 Frontend/Bad Spec/Backend/Retiring → Backend into Memory (L1/L2/L3/DRAM) and Core (Divider, Ports). Newer CPUs get levels 1 and 2 at once from the PERF_METRICS fixed counter. Per-node thresholds (Backend > 0.2, etc.). `--drilldown --only-bottleneck`.
- `counter-multiplex-vs-rerun`: when counters are insufficient, group-split multiplexing vs `--no-multiplex` repeated runs.
- `perf-event-counter-groups`: split_groups.

## Use in training
For CPU simulation and data preprocessing processes, use `toplev -l2 --only-bottleneck -- python env_bench.py` → respond according to the bottleneck branch.

## Sources
- https://github.com/andikleen/pmu-tools/blob/2568760ffc9394ddaa7a71f0c39930e780cf2dca/toplev.py
- https://github.com/andikleen/pmu-tools/blob/2568760ffc9394ddaa7a71f0c39930e780cf2dca/spr_server_ratios.py
