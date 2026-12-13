# Route only ambiguous cases where rounding could change results (grazing, endpoints, ties) to the slow single-sensor path; batched results stay bitwise identical (`ambiguity-fallback-exact-path`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Only ambiguous cases where rounding could change results (grazing, endpoints, equal distance) take the slow single-sensor path; batch results guaranteed bit-identical

## Cases

### [hanruihua/ir-sim](../../analyses/hanruihua__ir-sim.md)

- Evidence: [irsim/lib/algorithm/ray_cast2d_batch.py · module docstring 'A scan that rounding could decide is ambiguous', 'Bit for bit'](https://github.com/hanruihua/ir-sim/blob/788a604c83220773866e08b8b7b65b89a93574b4/irsim/lib/algorithm/ray_cast2d_batch.py)
- Use in training: When adding a fast batch path, keep bit identity with prior results via ambiguity detection plus exact-path fallback to preserve training reproducibility.
- Pitfalls: using FMA or BLAS changes rounding and breaks bit identity

```
# each crossing uses the same elementwise products in the same order, without
# fused or BLAS arithmetic, which rounds differently.
```

