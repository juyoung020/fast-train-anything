# deepseek-ai/LPLB — linear-programming-based MoE load balancer

## Overview
Where EPLB handles static imbalance (experts that are always heavy), LPLB handles **per-batch** imbalance that comes from the randomness of small batches. It treats replicas as "original-expert GPU ↔ replica GPU" edges and solves, on the GPU for every batch, an LP that flows tokens within edge capacity (the number of tokens assigned to that replica in this batch) to reduce the maximum load inside an EP group. Research stage.

## Speed claims
| Claim | Source | Condition |
|---|---|---|
| In-node solve ~100 µs (longer across nodes) | README | Cube8P2E, Hopper |

## Techniques

### 1. Interior-point LP inside a single block (single-block-lp-solver-in-smem)
- Location: `lplb/resources/csrc-tmpl/minilp.cu` `kernel_solve`.
- The problem sizes `NC = G + G*DUP` and `NV = 2*G*DUP + G + 2` are made macro constants, and the matrix A, AX²Aᵀ, x, r and d are all placed in a `smem_variables` struct (shared memory). One grid block = one EP group.
- Iteration: affine-scaling (Dikin) interior point, fixed at 5 iterations. Each iteration: `matmulNT<NC,NC,NV>` (cuBLASDx) → `posv` (cuSolverDx Cholesky) → direction d, step `alpha = 0.999 / d_max`, `x *= 1 - alpha*d`.
- If the convergence check (`d_max < 0.1`, artificial variable x[NV-1] < 1e-4) fails, `avail_flag=false` → the existing assignment is kept, and the success count is atomicAdd'ed into the global counter `avail_num`.
- Trick: fixing the iteration count removes branches and host round trips. Failure falls back safely to the "don't use it" side.

### 2. In-kernel load aggregation (gpu-initiated-rdma)
- Inter-node: only thread 0 of block 0 does an allgather with `nvshmem_putmem_signal_nbi` (minimizing the number of messages) → `nvshmem_signal_wait_until`.
- Intra-node: write to the IPC pointer array `workload_buf_intra[device]` and spin on the `cuda::atomic<..., thread_scope_system>` flag `fetch_add(release)` / `load(acquire)`.
- Afterwards `cg::this_grid().sync()`: aggregation and solving in one kernel with a cooperative grid.
- The README states that NVLink/NVSHMEM is used instead of `torch.distributed.allreduce` (the DeepEP buffer's communicator can be reused).

### 3. Warp-reduction normalization
Normalize the load so its maximum is 1: one warp does a `__shfl_xor_sync` butterfly.

## Pitfalls (README limitations)
- Balances only token counts, ignoring the nonlinearity of grouped GEMM time.
- 100 µs is not negligible for small batches.
- Can be worse than EPLB under extreme global imbalance (since several replicas of the same original expert are not given).

## Use in training
A pattern that solves a small decision problem every step (distribution, scheduling, batch size) in one GPU block, removing host synchronization: make the problem size a compile-time constant → keep it resident in shared memory → fixed iterations + a default on failure.

## Verification
`tests/test_solve.py`, `tests/test_idx_processing.py` (pytest).

## Sources
- https://github.com/deepseek-ai/LPLB/blob/0490f79452f7ef277e814449600b1b1dd4c663b3/lplb/resources/csrc-tmpl/minilp.cu
- https://github.com/deepseek-ai/LPLB/blob/0490f79452f7ef277e814449600b1b1dd4c663b3/lplb/planner.py
- https://github.com/deepseek-ai/LPLB/blob/0490f79452f7ef277e814449600b1b1dd4c663b3/README.md
