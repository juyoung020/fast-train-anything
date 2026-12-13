# Reduced MJX settings for RL: minimal solver iterations (Newton often 1) (`rl-solver-settings-reduction`)

- Category: `integrator-solver`
- Bottleneck: `algorithmic-complexity`, `iteration-count`
- Repositories: 1

Also known as: Trimmed MJX settings for RL; minimal solver iterations (Newton often 1), explicit contact pairs, maxhullvert≤64, eulerdamp off, XLA triton GEMM flag

## Cases

### [google-deepmind/mujoco](../../analyses/google-deepmind__mujoco.md)

- Evidence: [doc/mjx.rst · performance tuning / GPU performance](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/doc/mjx.rst)
- Effect: claim: triton GEMM up to 30%, TPU sparse+Newton 2-3x, GPU dense 10-20%; source: doc/mjx.rst; conditions: MJX-JAX
- Use in training: RL sims cut solver iterations to the stability limit and keep only needed contact pairs.
- Pitfalls: result-changing; only down to the stability limit

```
The NEWTON Solver delivers excellent convergence with very few (often just one) solver iterations
XLA_FLAGS=--xla_gpu_triton_gemm_any=true ... This can yield a 30% speedup on NVIDIA GPUs.
```

