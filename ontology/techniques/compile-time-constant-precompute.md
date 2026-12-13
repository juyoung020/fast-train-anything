# Compute operator constants (eigenvalues, inverses) once outside tracing with jax.ensure_compile_time_eval (`compile-time-constant-precompute`)

- Category: `jit-compilation`
- Bottleneck: `recompilation`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Compute operator constants (eigenvalues, inverses) once outside tracing via jax.ensure_compile_time_eval

## Cases

### [dynamicslab/hydrogym](../../analyses/dynamicslab__hydrogym.md)

- Evidence: [hydrogym/jax/solvers/channel_fd.py · ChannelFD._solve_direct](https://github.com/dynamicslab/hydrogym/blob/11cf5773b7c39cdf866bc8caf385a0612337ec07/hydrogym/jax/solvers/channel_fd.py)
- Use in training: Avoid tracer leaks when constants like obs-normalization matrices or tables are first built inside jit
- Pitfalls: Prevents constants leaking as tracers when the first call is inside jit/grad

```
if self._direct is None:
    with jax.ensure_compile_time_eval():  # constants, never tracers
        self._direct = _DirectPoisson(self)
```

