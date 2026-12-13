# waymo-research/waymax — a JAX autonomous-driving simulator

## Overview
Based on WOMD logs, state, road graph and signals are represented in fixed shapes with `MaskedArray` (value + validity mask). Dynamics are an invertible bicycle model and delta. Rollouts use `lax.scan`.

## Speed claims
No numbers in the repository.

## Techniques
1. **Mask-based fixed-shape state** (`datatypes/array.py::MaskedArray`): no recompilation even when the number of entities differs.
2. **scan rollout** (`env/rollout.py::rollout`): the whole of actions, step, metrics and reward in a single `jax.lax.scan`.
3. **top-k road-point filter** (`roadgraph.py::filter_topk_roadgraph_points`): invalid points set to inf, then `lax.top_k`.
4. **Input pipeline** (`dataloader_utils.py::tf_examples_dataset`): per-process file shards → interleave (AUTOTUNE) → per-host-seeded shuffle → parallel map → parallel batch (`[local_device_count, per_device]`).

## Use in training
For log-replay environments, hide decoding and preprocessing in a CPU parallel pipeline, and on the device side use mask-based fixed shapes + scan.

## Anti-patterns
- A scan output that stacks all metrics every step is wasteful in training rollouts.

## Sources
- https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/datatypes/array.py
- https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/env/rollout.py
- https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/datatypes/roadgraph.py
- https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/dataloader/dataloader_utils.py
- https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/dynamics/bicycle_model.py
