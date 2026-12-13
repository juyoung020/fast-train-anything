# jax-ml/jax

## Overview
jit, grad, vmap and sharding transformations + XLA. The foundation framework for training and GPU simulation acceleration. Performance-related sources (pjit, compilation cache, recomputation, scan, Pallas) and GPU performance documents were read selectively.

## Speed claims
No repository-level numbers.

## Techniques
1. **Whole-step jit + C++ cache**: `pjit.py::_cpp_pjit`, `make_jit_cpp_cache(8192)`, fastpath data.
2. **Persistent compilation cache**: `compilation_cache.py` (zstd/zlib), `cache_key.py` (sha256 of module, platform, XLA flags, options and devices), the autotune cache directory is also stored. Trust-boundary warning.
3. **Buffer donation**: `donate_argnums`.
4. **Asynchronous dispatch**: Arrays are futures, and print/float synchronize. Measure with `block_until_ready`.
5. **Recomputation policy**: `checkpoint_policies.dots_with_no_batch_dims_saveable`, name-based, CPU offload.
6. **scan unroll**.
7. **Latency-hiding scheduler + PGLE**, collective-combining thresholds, NCCL flags.
8. **bf16 matmul**, **Pallas** kernels.

Use in training: an RL training loop has (1)+(3)+(4) as the baseline, (2) if restarts and sweeps are frequent, and (5) for differentiating long rollouts.

## Verification and measurement
- Principle of measuring excluding compilation + block_until_ready.

## Anti-patterns
- Time measurement without synchronization, print inside loops.

## Sources
- https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/jax/_src/pjit.py
- https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/jax/_src/compilation_cache.py
- https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/jax/_src/cache_key.py
- https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/docs/gpu_performance_tips.md
- https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/docs/gradient-checkpointing.md
- https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/docs/buffer_donation.md
