# libffcv/ffcv analysis

Commit 3a12966b3afe3a81733a732e633317d747bfaac7 · stagnant since 2024-06

## Overview
A loader that converts the dataset into a single page-structured file (.beton), and runs preprocessing compiled with Numba on threads.

## Speed claims
| Setting | Time | top-1 |
|---|---|---|
| RN50 16 epochs 8xA100 | 14.9 min | 0.738 |
| RN50 88 epochs 8xA100 | 77.2 min | 0.784 |
(includes the effect of the recipe)

## Techniques (from the viewpoint of reducing preprocessing)
- **JIT preprocessing (jit-compiled-data-pipeline)**: `njit(fastmath, nogil, parallel)` → thread parallelism without process serialization.
- **Lookup-table normalization (lookup-table-normalize)**: `table[(x-mean)/std]` 256 entries, on the GPU `output = table[input*3 + i%3]`: send as uint8 and convert on the GPU.
- **Quasi-random order (page-aware-quasi-random-order)**, **page prefetch schedule (page-prefetch-schedule)**: reuse slots by first and last use batch, prefetch 3 batches ahead.
- **Preallocated slots (preallocated-batch-slots)**: batches_ahead+2 slots, a CUDA stream per slot.

## Pitfalls
The numba and torch thread counts change together → beware of oversubscription. Distributed quasi-random is not implemented.

## Sources
- https://github.com/libffcv/ffcv/blob/3a12966b3afe3a81733a732e633317d747bfaac7/ffcv/pipeline/compiler.py
- https://github.com/libffcv/ffcv/blob/3a12966b3afe3a81733a732e633317d747bfaac7/ffcv/traversal_order/quasi_random.py
- https://github.com/libffcv/ffcv/blob/3a12966b3afe3a81733a732e633317d747bfaac7/ffcv/memory_managers/process_cache/schedule.py
- https://github.com/libffcv/ffcv/blob/3a12966b3afe3a81733a732e633317d747bfaac7/ffcv/transforms/normalize.py
- https://github.com/libffcv/ffcv/blob/3a12966b3afe3a81733a732e633317d747bfaac7/ffcv/loader/epoch_iterator.py
