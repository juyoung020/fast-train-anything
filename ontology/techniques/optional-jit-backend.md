# Runtime selection of numpy/numba/JAX backends (`optional-jit-backend`)

- Category: `jit-compilation`
- Bottleneck: `python-overhead`, `recompilation`
- Repositories: 2

Also known as: Runtime selection of numpy/numba/JAX backends, lazy compilation with numba njit(cache=True, parallel=True), lru_cache for JAX kernels / With numba installed, njit(cache=True, nogil=True) cast kernel; otherwise a NumPy chunked kernel

## Cases

### [SMTorg/smt](../../analyses/SMTorg__smt.md)

- Evidence: [smt/surrogate_models/rmts_backend.py · _resolve_backend / _get_numba_kernels / _get_rmtb_dim_eval_jax](https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/surrogate_models/rmts_backend.py), [smt/surrogate_models/krg_based/krg_jax.py · make_krg_jax_predictor (predictor for jax.grad/jacobian)](https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/surrogate_models/krg_based/krg_jax.py)
- Use in training: Keep hot functions as optional JIT backends and remove recompile cost on reruns with a disk cache (cache=True).
- Pitfalls: Without optional dependencies it silently falls back to numpy - the speed difference varies by environment

```
rmtb_kernel = njit(cache=True, parallel=True)(_rmtb_jac_numba_raw)
@lru_cache(maxsize=128)
def _get_rmtb_dim_eval_jax(order, ncp, deriv_order):
```

### [hanruihua/ir-sim](../../analyses/hanruihua__ir-sim.md)

- Evidence: [irsim/lib/algorithm/ray_cast2d_batch.py · cast_kernel (@njit(cache=True, nogil=True)), NUMBA_AVAILABLE](https://github.com/hanruihua/ir-sim/blob/788a604c83220773866e08b8b7b65b89a93574b4/irsim/lib/algorithm/ray_cast2d_batch.py)
- Use in training: Keep JIT kernels as an optional dependency while keeping a pure NumPy path with identical results.

