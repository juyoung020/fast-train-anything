# Fold producer buffers to the consumer window size (modulo-indexed ring buffer) to stay cache-resident; round up to vector-width multiples for register allocation (`storage-folding-ring-buffer`)

- Category: `memory-saving`
- Bottleneck: `cache-miss`, `memory-bandwidth`, `memory-capacity`
- Repositories: 1

Also known as: Fold producer buffers to the window size the consumer needs (modulo-indexed ring buffer) to stay cache-resident; for register allocation round up to a vector-width multiple

## Cases

### [halide/Halide](../../analyses/halide__Halide.md)

- Evidence: [src/StorageFolding.cpp · fold_storage / StorageFolding](https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/StorageFolding.cpp)
- Use in training: Buffers needing only the last k items (timestep stencils, n-step returns, frame stacks) use a k-slot ring buffer instead of the full one
- Pitfalls: If vectorized access crosses a fold boundary, dense vector access turns into gather/scatter; by default never fold along the vectorized axis

```
// Fold the storage of a function in a particular dimension by a particular factor
// ... Allocations in registers are still folded, with the
// factor rounded up to a multiple of the width, so that register rotation can
// move whole vectors.
```

