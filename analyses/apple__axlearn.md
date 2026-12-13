# apple/axlearn — JAX training library (XLA flags and asynchronous checkpoints)

## Overview
Large-scale JAX training framework. The material for training speedup is `axlearn/common/compiler_options.py` (per-generation XLA flags), `checkpointer.py` and `input_dispatch.py`. relevance partial.

## Techniques
1. **XLA latency-hiding flag bundle**: latency hiding scheduler (+2 reruns), async all-gather/permute/collective fusion, compute-collective overlap, raised VMEM limit (large blocks), host offload overlap 24. Comments hold measured notes such as "quality difference of SC allreduce offload on v6e → turned off".
2. **Asynchronous checkpoint + concurrent GB limit**.
3. **Logical/physical batch dispatch**: only some hosts read the input.

## Use in training
In JAX training, first try turning on communication overlap with flags, and also run quality-regression checks on speed flags.

## Sources
- https://github.com/apple/axlearn/blob/34aed43c1b6e581c4753d06d7cbeedd5010ef26b/axlearn/common/compiler_options.py
- https://github.com/apple/axlearn/blob/34aed43c1b6e581c4753d06d7cbeedd5010ef26b/axlearn/common/checkpointer.py
- https://github.com/apple/axlearn/blob/34aed43c1b6e581c4753d06d7cbeedd5010ef26b/axlearn/common/input_dispatch.py
