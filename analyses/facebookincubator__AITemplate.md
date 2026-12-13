# facebookincubator/AITemplate — template-based inference compiler

Commit `42a765e0b530230bd9e2cd37c03200ac4aace2e8`. Read memory_planning.py and the fusion passes. relevance partial (inference only, declining activity).

## Techniques
1. **Size-first greedy memory assignment** (`liveness-buffer-reuse`, existing): live-range records are placed in descending size at the lowest non-overlapping offset, and views share the original's offset.
2. **permute+GEMM pattern fusion** (`pattern-match-subgraph-fusion`, existing).

## Sources
- https://github.com/facebookincubator/AITemplate/blob/42a765e0b530230bd9e2cd37c03200ac4aace2e8/python/aitemplate/compiler/transform/memory_planning.py
- https://github.com/facebookincubator/AITemplate/blob/42a765e0b530230bd9e2cd37c03200ac4aace2e8/python/aitemplate/compiler/transform/fuse_permute_bmm_and_gemm.py
