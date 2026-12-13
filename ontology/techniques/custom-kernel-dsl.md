# Block-level custom kernels with Pallas (+ cost estimates) (`custom-kernel-dsl`)

- Category: `kernel-fusion`
- Bottleneck: `launch-overhead`, `memory-roundtrip`
- Repositories: 1

Also known as: Block-level user kernels with Pallas (+ cost estimates)

## Cases

### [jax-ml/jax](../../analyses/jax-ml__jax.md)

- Evidence: [jax/_src/pallas/pallas_call.py · pallas_call](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/jax/_src/pallas/pallas_call.py), [jax/_src/pallas/cost_estimate.py · cost estimate](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/jax/_src/pallas/cost_estimate.py)
- Use in training: Hand-write hotspots XLA cannot fuse (custom attention, sim kernels) in Pallas and embed them in the jit graph.

