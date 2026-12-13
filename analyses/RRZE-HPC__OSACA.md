# RRZE-HPC/OSACA

## Overview
Open Source Architecture Code Analyzer. Statically analyzes the innermost-loop assembly: port-pressure throughput, critical path, loop-carried dependency (LCD).

## Techniques
- `static-port-pressure-throughput`: `assign_optimal_throughput`: redistributes the load of instructions that can go to several ports so that the maximum port pressure is minimal. The result = the lower bound on cycles per loop iteration.
- `loop-carried-dependency-analysis`: `kernel_dg.py`: networkx DAG, `dag_longest_path(weight="latency")`, detection of cycles across iterations. If LCD > throughput it is latency-bound → multiple accumulators and unrolling.
- `microbench-calibrated-machine-model`: YAML database from ibench/asmbench/PMEvo results.

## Use in training
Feed the `-S` output of a NEON/AVX hot loop in, check port saturation and dependency chains, and then decide the unroll degree.

## Sources
- https://github.com/RRZE-HPC/OSACA/blob/5d67ec8dae26c1f9d2725ab76d342e7c374e2da4/osaca/semantics/arch_semantics.py
- https://github.com/RRZE-HPC/OSACA/blob/5d67ec8dae26c1f9d2725ab76d342e7c374e2da4/osaca/semantics/kernel_dg.py
- https://github.com/RRZE-HPC/OSACA/blob/5d67ec8dae26c1f9d2725ab76d342e7c374e2da4/README.rst
