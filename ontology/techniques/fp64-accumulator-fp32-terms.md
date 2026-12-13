# Terms in float32, only atomic accumulators in float64: run-to-run gradient spread 5.1e-6 to 1.5e-14, removing IPOPT line-search stalls (`fp64-accumulator-fp32-terms`)

- Category: `precision`
- Bottleneck: `iteration-count`, `numerical-drift`
- Repositories: 1

Also known as: Terms in float32, only the atomic accumulator in float64 — run-to-run gradient spread 5.1e-6 -> 1.5e-14, removing IPOPT line-search stalls

## Cases

### [leggedrobotics/foci](../../analyses/leggedrobotics__foci.md)

- Evidence: [src/environment/convolution.py · kernel_forward_static (intermediate float64)](https://github.com/leggedrobotics/foci/blob/0e38d7e253fd93650307457ca50270d76b497340/src/environment/convolution.py)
- Effect: claim: gradient run-to-run spread 5.1e-6 -> 1.5e-14; source: src/environment/convolution.py; conditions: 2e5 obstacles, 7 body points
- Use in training: When feeding losses/gradients built from GPU atomic sums into deterministic optimizers (line search, BFGS), promote only the accumulator to FP64 to remove jitter.
- Pitfalls: Atomic accumulation order is nondeterministic — accumulator precision only reduces jitter, it is not bitwise determinism

```
# stays in float32 (that is the precision of the uploaded splat data), but the
# ACCUMULATORS are float64.  Measured on 2e5 obstacles and 7 body points, the
# gradient's run-to-run spread at a FIXED x is 5.1e-6 relative with a float32
# accumulator and 1.5e-14 with a float64 one.  5e-6 of jitter on the gradient
# is enough to stall IPOPT's line search near its 1e-3 tolerance
```

