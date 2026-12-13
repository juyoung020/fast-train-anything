# gfo-project/Gradient-Free-Optimizers

## Overview
A collection of gradient-free optimizers for discrete grid search spaces (local/global/population/SMBO/grid). ask-tell, evaluation cache, distributed backends. relevance: partial (HPO).

## Speed claims
None. Qualitative guidance in `docs/source/troubleshooting/performance.rst`.

## Techniques
1. **Evaluation cache** (`_memory.py::CachedObjectiveAdapter`): positional index tuple keys. Exact hits thanks to grid discretization.
2. **SQLite WAL persistent cache and process sharing** (`_storage/_sqlite.py`), Manager DictProxy sharing. No NFS.
3. **Warm start**: initialize the cache and SMBO training data from previous search_data.
4. **Distributed evaluation backend** (`_distributed/_base.py`): synchronous batches / asynchronous (as they finish).
5. **Algorithm selection by objective cost**: cheap objectives = random and hill climbing, expensive = Bayesian (GP O(n³)), 100+ iterations = Forest.
6. **Acquisition candidate subsampling** (`smb_opt/smbo.py`): default random 1e6, max_sample_size 1e7.
7. **Forced array-backend selection** (`GFO_ARRAY_BACKEND`): prevents silent downgrades.

## Verification
Multi-seed mean-score threshold tests (`tests/local_test_performance`).

## Anti-patterns
Progress bars and search_data accumulation are overhead for cheap objectives.

## Sources
- https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/src/gradient_free_optimizers/_memory.py
- https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/src/gradient_free_optimizers/_storage/_sqlite.py
- https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/src/gradient_free_optimizers/_distributed/_base.py
- https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/docs/source/troubleshooting/performance.rst
- https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/src/gradient_free_optimizers/optimizers/smb_opt/smbo.py
