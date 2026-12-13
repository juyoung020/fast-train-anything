# Unroll loop bodies via the lax.scan unroll argument (`scan-unroll`)

- Category: `kernel-structure`
- Bottleneck: `launch-overhead`
- Repositories: 1

## Cases

### [jax-ml/jax](../../analyses/jax-ml__jax.md)

- Evidence: [jax/_src/lax/control_flow/loops.py · scan(unroll: int | bool = 1)](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/jax/_src/lax/control_flow/loops.py)
- Use in training: For sim substep scans with short bodies, raise unroll to 2–8 to change loop overhead/fusion opportunities, then measure.
- Pitfalls: More unrolling increases compile time and code size

