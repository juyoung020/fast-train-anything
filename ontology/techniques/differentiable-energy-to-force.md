# Write only the energy function; forces generated automatically by jax.grad (`differentiable-energy-to-force`)

- Category: `differentiation`
- Bottleneck: `correctness-risk`, `developer-time`
- Repositories: 1

Also known as: Write only the energy function; forces auto-generated via jax.grad

## Cases

### [jax-md/jax-md](../../analyses/jax-md__jax-md.md)

- Evidence: [jax_md/quantity.py · force](https://github.com/jax-md/jax-md/blob/a279379b55110a9a9cb29957b9775ad7da8dbe90/jax_md/quantity.py)
- Use in training: Surrogate potential and reward gradients without manual differentiation
- Pitfalls: Uses more memory and compute than hand-written force kernels (backward graph)

