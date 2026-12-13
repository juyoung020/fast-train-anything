# spcl/dace — a dataflow-graph transformation compiler

Commit `d9a2480f10059924f9ae6f48a6ec6b6ff412e131`. Read centered on auto_optimize.py. relevance partial.

## Techniques
1. **Atomic tile accumulation** (`tile-atomics-to-local-accumulator`): tile the write-conflict map to accumulate locally and then reduce with atomics (extra viewpoint: thread-sync-reduction).
2. **Persistent temporary arrays** (`persistent-transient-allocation`): removes repeated allocation, small arrays on the stack.
3. **Greedy map fusion** (`launch-coalescing`, existing).

## Sources
- https://github.com/spcl/dace/blob/d9a2480f10059924f9ae6f48a6ec6b6ff412e131/dace/transformation/auto/auto_optimize.py
- https://github.com/spcl/dace/blob/d9a2480f10059924f9ae6f48a6ec6b6ff412e131/dace/transformation/dataflow/map_fusion.py
