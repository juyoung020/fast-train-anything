# llvm/llvm-project — MLIR GPU code-generation transformations (partial)

Commit `8368520b5b593d7da8c08a5d73d66d7e53c3c576`. A huge repository, so only 5 MLIR transformation files were read. relevance partial (infrastructure), but the tricks are at the register and shared-memory level.

## Techniques
### 1. Shared-memory XOR swizzle (`smem-swizzle-bank-conflict`)
`NVGPU/Transforms/OptimizeSharedMemory.cpp::permuteVectorOffset`
```cpp
// 128B line, based on 128-bit vectors
permuteEveryN = max(1, 128 / (dimSize(tgt) * elemBits / 8));   // if rows are short, change the pattern every N rows
// bits[0:N] = element within vector, bits[N:M] = vector index → XOR with the lower (M-N) bits of the row index
permutedVectorIdx = xor(indices[tgtDim], (src & mask) << shift);
```
All read and write indices of the same buffer must be changed together. The column size must be a power of two.

### 2. Loop software pipelining (`modulo-scheduled-loop-pipelining`)
`SCF/Transforms/LoopPipelining.cpp`: when the caller gives per-operation stages, it generates the prologue/kernel/epilogue and verifies the producer-consumer distance. Triton's and IREE's multistage loads use this.

### 3. cp.async groups (`multistage-async-copy-pipeline`)
`NVGPU/Transforms/CreateAsyncGroups.cpp`: contiguous global→shared transfers go through `device_async_copy`. They do not pass through registers. A passthru mask is not possible (zero fill).

### 4. Shared-memory promotion (`smem-promotion-subview`)
`Linalg/Transforms/Promotion.cpp`: copies a tile subview into a fast-memory buffer.

### 5. Outer-product FMA lowering (`register-blocked-microkernel`)
`Vector/Transforms/LowerVectorContract.cpp`: contract → a chain of outerproducts along K → `vector.fma`.

## Verification
lit/FileCheck IR tests (`mlir/test/Dialect/NVGPU/`).

## Sources
- https://github.com/llvm/llvm-project/blob/8368520b5b593d7da8c08a5d73d66d7e53c3c576/mlir/lib/Dialect/NVGPU/Transforms/OptimizeSharedMemory.cpp
- https://github.com/llvm/llvm-project/blob/8368520b5b593d7da8c08a5d73d66d7e53c3c576/mlir/lib/Dialect/SCF/Transforms/LoopPipelining.cpp
- https://github.com/llvm/llvm-project/blob/8368520b5b593d7da8c08a5d73d66d7e53c3c576/mlir/lib/Dialect/NVGPU/Transforms/CreateAsyncGroups.cpp
- https://github.com/llvm/llvm-project/blob/8368520b5b593d7da8c08a5d73d66d7e53c3c576/mlir/lib/Dialect/Linalg/Transforms/Promotion.cpp
- https://github.com/llvm/llvm-project/blob/8368520b5b593d7da8c08a5d73d66d7e53c3c576/mlir/lib/Dialect/Vector/Transforms/LowerVectorContract.cpp
