# Read register and shared-memory usage from precompilation, compute occupancy and fix grid to SMs x occupancy (`occupancy-sized-persistent-grid`)

- Category: `registers-occupancy`
- Bottleneck: `launch-overhead`, `low-occupancy`
- Repositories: 1

Also known as: Read register and shared-memory usage from a pre-compile to compute occupancy and fix the grid to SM x occupancy

## Cases

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- Evidence: [python/tutorials/02-fused-softmax.py · softmax (kernel.warmup, n_regs, occupancy, num_programs)](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/02-fused-softmax.py)
- Use in training: Run row-wise kernels (normalization, softmax, reward computation) on a persistent grid fitted to the SM count to cut launch and tail cost
- Pitfalls: Per-device register count (NUM_REGS) and shared-memory limits must be read at run time to be portable

```
kernel = softmax_kernel.warmup(..., num_stages=num_stages, num_warps=num_warps, grid=(1, ))
n_regs = kernel.n_regs
occupancy = NUM_REGS // (n_regs * WARP_SIZE * num_warps)
occupancy = min(occupancy, SIZE_SMEM // size_smem)
num_programs = NUM_SM * occupancy
for row_idx in tl.range(row_start, n_rows, row_step, num_stages=num_stages): ...
```

