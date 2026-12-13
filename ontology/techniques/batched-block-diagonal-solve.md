# Gather many independent small systems into block-diagonal CSR for cuSOLVER batched QR (symbolic analysis reused once) (`batched-block-diagonal-solve`)

- Category: `linear-algebra`
- Bottleneck: `launch-overhead`, `low-occupancy`
- Repositories: 1

Also known as: Gather many independent small systems into a block-diagonal CSR for cuSOLVER batched QR (symbolic analysis reused once)

## Cases

### [llnl/sundials](../../analyses/llnl__sundials.md)

- Evidence: [src/sunlinsol/cusolversp/sunlinsol_cusolversp_batchqr.cu · cusolverSpXcsrqrAnalysisBatched, cusolverSpDcsrqrsvBatched (nblock, blockrows, blocknnz)](https://github.com/llnl/sundials/blob/312fc0f3684f27209ca9dc9249d194436eb41a7a/src/sunlinsol/cusolversp/sunlinsol_cusolversp_batchqr.cu)
- Use in training: Solve implicit-integration linear systems of N envs (same shape) as one block-diagonal batch to fill the GPU.
- Pitfalls: Symbolic analysis must be redone if the sparsity structure changes (no-reuse comment)

