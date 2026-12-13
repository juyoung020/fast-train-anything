# Pad shared-memory tile rows by vector length (storage_align factor=8, offset=vec_len) to avoid bank conflicts (`smem-row-padding`)

- Category: `memory-layout`
- Bottleneck: `latency-bound`, `memory-bandwidth`, `uncoalesced-access`
- Repositories: 3

Also known as: Extend the innermost dim of shared-memory allocs by paddingBits to reduce 2D read bank conflicts / Pad 1 column in 2D shared-memory tiles to remove bank conflicts

## Cases

### [Genesis-Embodied-AI/Genesis](../../analyses/Genesis-Embodied-AI__Genesis.md)

- Evidence: [genesis/engine/solvers/rigid/constraint/solver.py · cholesky_packed_tile_shape](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/constraint/solver.py)
- Use in training: Allocate small matrix tiles with column-wise reads as (n, n+1)

### [apache/tvm](../../analyses/apache__tvm.md)

- Evidence: [python/tvm/s_tir/dlight/gpu/matmul.py · Matmul.apply._cooperative_fetch](https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/python/tvm/s_tir/dlight/gpu/matmul.py)
- Use in training: In hand-written kernels reading 2D shared-memory tiles column-wise, pad row length by +vector width
- Pitfalls: Padding increases shared-memory use; XOR swizzle needs no extra memory

```
block = sch.cache_read(main_block, index, "shared")
sch.compute_at(block, ko, preserve_unit_loops=True)
ty, tx, _, vec = sch.split(sch.fuse(*loops),
    factors=[config.block_size_y, config.block_size_x, None, vec_len])
sch.vectorize(vec)
if config.storage_align:
    sch.storage_align(block, 0, axis=1, factor=8, offset=vec_len)
```

### [iree-org/iree](../../analyses/iree-org__iree.md)

- Evidence: [compiler/src/iree/compiler/Codegen/Common/GPU/GPUReduceBankConflicts.cpp · padAlloc](https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/compiler/src/iree/compiler/Codegen/Common/GPU/GPUReduceBankConflicts.cpp)
- Use in training: Pad shared-memory tile rows by 4–8 elements in hand-written kernels
- Pitfalls: Cannot pad if there are collapse_shape users (breaks contiguity)

```
/// Pad out the inner dimension of the `memref.alloc` op in order reduce the
/// chances to have bank conflicts when reading 2D shapes within shared memory.
int64_t paddingSize = paddingSizeBits / bitwidth;
shape.back() = shape.back() + paddingSize;
```

