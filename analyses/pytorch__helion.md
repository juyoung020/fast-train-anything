# pytorch/helion — a tile DSL + differential-evolution autotuning

Commit `17a8d6d2ddd6f2b34f2a4e3b7de4f5734609cad1`. Read the README and part of the autotuner. relevance core.

## Techniques
1. **Differential-evolution autotuning** (`differential-evolution-autotune`): the configuration space is derived automatically from the kernel (blocks, loop order, L2 grouping, unrolling, warp specialization, stages, multi-buffering, indexing pointer/block_ptr/TensorDescriptor, PID mapping).
2. **Re-measuring suspect candidates** (`rebenchmark-suspicious-finalists`): only the top 8 are measured again in an isolated process.
3. **L2 group tile order** (`l2-tile-rasterization-swizzle`, existing).

## Sources
- https://github.com/pytorch/helion/blob/17a8d6d2ddd6f2b34f2a4e3b7de4f5734609cad1/README.md
- https://github.com/pytorch/helion/blob/17a8d6d2ddd6f2b34f2a4e3b7de4f5734609cad1/helion/autotuner/differential_evolution.py
- https://github.com/pytorch/helion/blob/17a8d6d2ddd6f2b34f2a4e3b7de4f5734609cad1/helion/autotuner/base_search.py
