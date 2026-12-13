# Lightning-AI/lightning-thunder — trace-transforming compiler

Commit `697b83fe17b1843f0136f25a266bf9ebe0b09640`.

## Techniques
1. **Min-cut recomputation** (`min-cut-fusion-boundary-remat`): `rematerialization.py::find_cut`: between producer and consumer fusions with an igraph min cut; matmul, reduction and random outputs are forced to be saved.
2. **Stateless Philox** (`stateless-philox-rng-recompute`): `replace_uniform`: regenerates dropout masks from (seed, offset) instead of storing them.
3. **Executor priority claims** (`executor-priority-dispatch`): `passes.py`.
4. **Release after last use** (`liveness-buffer-reuse`): `del_last_used`.
5. **CUDA Graph transform** (`cuda-graph-capture`): cache keyed by argument descriptors.

## Use in training
If RL domain randomization and noise are made with a counter-based RNG, they can be reproduced and recomputed without storage.

## Sources
- https://github.com/Lightning-AI/lightning-thunder/blob/697b83fe17b1843f0136f25a266bf9ebe0b09640/thunder/core/rematerialization.py
- https://github.com/Lightning-AI/lightning-thunder/blob/697b83fe17b1843f0136f25a266bf9ebe0b09640/thunder/executors/passes.py
- https://github.com/Lightning-AI/lightning-thunder/blob/697b83fe17b1843f0136f25a266bf9ebe0b09640/thunder/transforms/cudagraph.py
