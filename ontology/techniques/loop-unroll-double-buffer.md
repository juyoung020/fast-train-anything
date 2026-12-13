# Unroll known-trip-count loops 2x (peel the first iteration if odd) to double-buffer inputs and outputs across iterations (`loop-unroll-double-buffer`)

- Category: `async-pipelining`
- Bottleneck: `communication`, `memory-roundtrip`
- Repositories: 1

Also known as: Unroll a loop with a known trip count 2x (peeling the first iteration if odd) to double-buffer inputs and outputs across iterations

## Cases

### [openxla/xla](../../analyses/openxla__xla.md)

- Evidence: [xla/backends/gpu/hlo/transforms/double_buffer_loop_unrolling.h · DoubleBufferLoopUnrolling (kDoubleBuffer / kFullUnroll)](https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/hlo/transforms/double_buffer_loop_unrolling.h)
- Use in training: In lax.scan rollouts and layer loops, use unroll=2 to overlap next-iteration data preparation with current compute
- Pitfalls: The trip count must be known at compile time, and unrolling flattens the call graph and increases compile time

```
//   This pass performs the unrolling-by-2 loop transformation
//   to effectively achieve double buffering between inputs and outputs
//   For odd number of iterations, the first iteration of the loop will be
//   peeled outside of the while loop to make the trip count an even number,
```

