# For loads shifting by one per iteration, carry the previous value in registers (loop carry) to drop redundant loads (`loop-carried-load-reuse`)

- Category: `registers-occupancy`
- Bottleneck: `cache-miss`, `memory-bandwidth`
- Repositories: 1

Also known as: Loads shifting by one each iteration pass previous values through registers (loop carry) to remove redundant loads

## Cases

### [halide/Halide](../../analyses/halide__Halide.md)

- Evidence: [src/LoopCarry.cpp · LoopCarryOverLoop](https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/LoopCarry.cpp)
- Use in training: In 1D stencil/filter kernels rotate neighbors through registers instead of rereading
- Pitfalls: Register usage grows with carried value count (limited by max_carried_values)

```
/** If an integer expression varies linearly with the variables in the
/** Carry loads over a single For loop body. */
```

