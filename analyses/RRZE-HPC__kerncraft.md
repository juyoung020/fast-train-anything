# RRZE-HPC/kerncraft

## Overview
C loop kernel + machine model YAML → Roofline / ECM prediction + measured benchmark. In-core uses OSACA/IACA/llvm-mca, caches use layer conditions and pycachesim.

## Techniques
- `ecm-performance-model`: `T = max(T_comp, Σ T_nOL)` (sum of non-overlapping L1←L2←L3←MEM transfers); at core count c, saturation is when `c·T_MEM > T_ECM + ...` → number of saturating cores.
- `roofline-analysis`: per-level arithmetic intensity × bandwidth.
- `layer-condition-cache-prediction`: analytical prediction of the hit level from the stencil reuse distance.
- `staticcheck-model-vs-measurement`: comparison with measurements using the Benchmark model.

## Use in training
Limit the number of CPU workers to the ECM saturation core count; beyond that only memory-bandwidth contention grows.

## Sources
- https://github.com/RRZE-HPC/kerncraft/blob/66433e629256bb3d0550a630de77ff23e2257006/kerncraft/models/ecm.py
- https://github.com/RRZE-HPC/kerncraft/blob/66433e629256bb3d0550a630de77ff23e2257006/kerncraft/models/roofline.py
- https://github.com/RRZE-HPC/kerncraft/blob/66433e629256bb3d0550a630de77ff23e2257006/kerncraft/cacheprediction.py
