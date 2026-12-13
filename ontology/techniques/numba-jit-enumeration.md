# Compile combination enumeration/validation loops with numba njit(parallel) and warm up in advance (`numba-jit-enumeration`)

- Category: `jit-compilation`
- Bottleneck: `python-overhead`, `recompilation`
- Repositories: 1

Also known as: Compile combination enumeration/validation loops with numba njit(parallel) and warm up beforehand

## Cases

### [jbussemaker/adsg-core](../../analyses/jbussemaker__adsg-core.md)

- Evidence: [adsg_core/optimization/assign_enc/matrix.py · _branch_matrices](https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/optimization/assign_enc/matrix.py), [adsg_core/optimization/assign_enc/selector.py · EncoderSelector.initialize_numba](https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/optimization/assign_enc/selector.py)
- Use in training: Always put JIT warmup before auto-selection/benchmarks judged by a time limit.
- Pitfalls: Compile once on a small problem first so JIT time does not eat the time limit (0.25 s)

```
@numba.njit(parallel=True)
def _branch_matrices(i_src, current_matrix, ...):
def initialize_numba(self):
    """Run a simple encoding problem so that numba functions are JIT compiled
    and compilation time doesn't influence selection timeouts"""
```

