# Elementwise products instead of GEMM for small blocks (`small-block-elementwise`)

- Category: `linear-algebra`
- Bottleneck: `launch-overhead`, `memory-bandwidth`, `tensor-core-underuse`
- Repositories: 2

Also known as: Call BLASFEO panel-major small-matrix kernels (syrk_ln_mn, potrf_l_mn, trsm, gemm_nt) directly, fusing operations by appending a vector as the matrix's last row / For block size ≤8, use broadcast elementwise multiply+sum (XLA fusion) instead of batched GEMM

## Cases

### [giovannicatalani/jax-rans](../../analyses/giovannicatalani__jax-rans.md)

- Evidence: [src/jaxrans/core/linalg.py · _matvec / _matmul (SMALL_BLOCK = 8)](https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/src/jaxrans/core/linalg.py)
- Use in training: Write small per-env matrix ops (4x4, 6x6) as elementwise products instead of batched matmul so they fuse with surrounding ops.

```
if block.shape[-1] <= SMALL_BLOCK:
    return jnp.sum(block * vector[..., None, :], axis=-1)
```

### [meco-group/fatrop](../../analyses/meco-group__fatrop.md)

- Evidence: [include/fatrop/linear_algebra/blasfeo_wrapper.hpp · blasfeo wrapper](https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/include/fatrop/linear_algebra/blasfeo_wrapper.hpp), [src/ocp/aug_system_solver.cpp · RSQrqt / BAbt (nu+nx+1 dimensions with a gradient row +1 appended to the matrix)](https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/src/ocp/aug_system_solver.cpp)
- Use in training: For small matrix ops of a few to tens of dimensions per stage, use small-matrix specialized kernels instead of generic BLAS and fuse the vector as the matrix's last row
- Pitfalls: BLASFEO panel-major layout loses its gain if converted on every call (seed memo)

```
// symmetric transformation, done a little different than in paper, in order to fuse LA operations
// AL[-1,:] <- AL[-1,:] + p_kp1^T
```

