# Promote operand subviews of tiled linalg ops to fast-memory (shared memory) buffers with inserted copies (`smem-promotion-subview`)

- Category: `cache-blocking`
- Bottleneck: `cache-miss`, `memory-bandwidth`
- Repositories: 1

Also known as: Promote operand subviews of tiled linalg ops into fast-memory (shared-memory) buffers and insert copies

## Cases

### [llvm/llvm-project](../../analyses/llvm__llvm-project.md)

- Evidence: [mlir/lib/Dialect/Linalg/Transforms/Promotion.cpp · promoteSubViews / defaultAllocBufferCallBack](https://github.com/llvm/llvm-project/blob/8368520b5b593d7da8c08a5d73d66d7e53c3c576/mlir/lib/Dialect/Linalg/Transforms/Promotion.cpp)
- Use in training: For ops with tile reuse (GEMM, stencils), move tiles into shared memory and do repeated reads there
- Pitfalls: Dynamic sizes are allocated at bounding-box size — risk of exceeding shared memory

```
/// Default allocation callback function. This allocates a promoted buffer when
/// no call back to do so is provided. The default is to allocate a
/// memref<..xi8> and return a view to get a memref type of shape
/// boundingSubViewSize.
```

