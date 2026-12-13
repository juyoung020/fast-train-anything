# pytorch/executorch analysis

## Overview
PyTorch's on-device runtime. torch.export → EXIR (edge dialect) → memory planning and delegation → .pte (flatbuffer). Commit `5c1e0df`.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| Core runtime about 50kB | docs/source/kernel-library-selective-build.md | Size figure |

## Techniques
1. **Greedy memory planning** (`exir/memory_planning.py::greedy/pick_shared_obj`). Among shared objects whose lifetimes do not overlap, assign to the one with the smallest size difference, grow the shared-object size to the max, and fix offsets at the end. `Verifier` checks overlap.
2. **Partitioner delegation** (`backends/xnnpack/partition/xnnpack_partitioner.py`): support is judged by per-operator constraint functions.
3. **Zero-copy external** (`XNNExecutor::prepare_args`): the tensor data pointer is kept as is, and only shapes are re-propagated.
4. **Portable C++ rules**: no malloc/new/threads/exceptions/containers, time and logging injected through the PAL.
5. **Selective build**: model op info → aggregation → kernel resolver.

## Anti-patterns
- Linear search over shared objects (TODO).

## Sources
- https://github.com/pytorch/executorch/blob/5c1e0df609ffae5c6373f5fbbebb28de1ddb6efd/exir/memory_planning.py
- https://github.com/pytorch/executorch/blob/5c1e0df609ffae5c6373f5fbbebb28de1ddb6efd/backends/xnnpack/partition/xnnpack_partitioner.py
- https://github.com/pytorch/executorch/blob/5c1e0df609ffae5c6373f5fbbebb28de1ddb6efd/backends/xnnpack/runtime/XNNExecutor.cpp
- https://github.com/pytorch/executorch/blob/5c1e0df609ffae5c6373f5fbbebb28de1ddb6efd/docs/source/portable-cpp-programming.md
- https://github.com/pytorch/executorch/blob/5c1e0df609ffae5c6373f5fbbebb28de1ddb6efd/docs/source/kernel-library-selective-build.md
