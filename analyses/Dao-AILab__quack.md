# Dao-AILab/quack analysis

## Overview
Memory-bound reduction kernels (RMSNorm, softmax, CE, LayerNorm) and GEMM + epilogue written in CuTe DSL (Python). The blog post `media/2025-07-10-membound-sol.md` is the textbook for "memory-bound kernels up to the rated limit". Commit read: `867ed5d`.

## Speed claims
| Claim | Condition |
|---|---|
| softmax 3.01 TB/s = 89.7% of DRAM rating | H100, 16K×131K FP32, cluster 4 |
| About 50% higher than torch.compile (3.01 vs 1.89 TB/s) | Axis 262k |
| Holds about 3 TB/s from 4k and up, faster than all baselines from 65k | H100 |

## Techniques
1. **128-bit TV layout loads**: cp.async GMEM→SMEM→registers.
2. **Hierarchical reduction**: thread → warp shuffle (butterfly) → block smem → cluster DSMEM (neighbor address via `mapa`, remote write `st.async ... mbarrier::complete_tx`, mbarrier wait).
3. **Spill avoidance**: for large rows, do not keep everything in registers; reload from smem/GMEM. Liger softmax spills at 65k and drops from 3.0 to 2.0 TB/s.
4. **One-load softmax**: the Triton two-load version has effective throughput of 2/3 even when DRAM is saturated.
5. Evaluate with **effective bandwidth**.

## Anti-patterns
- Too many registers → local-memory spill → HBM round trip.
- Looking only at DRAM throughput misses redundant loads.

## Use in training
For reduction kernels such as reward normalization, log-probabilities and normalization layers: 128-bit loads + hierarchical reduction, cluster DSMEM for long rows, and a target of 85~90% of HBM.

## Sources
- https://github.com/Dao-AILab/quack/blob/867ed5d9e229ccf99dcb9686a6c4e6675e1af0de/media/2025-07-10-membound-sol.md
- https://github.com/Dao-AILab/quack/blob/867ed5d9e229ccf99dcb9686a6c4e6675e1af0de/README.md
