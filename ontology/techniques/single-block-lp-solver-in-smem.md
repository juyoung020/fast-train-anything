# Small LP (constraints NC, variables NV compile-time constants) in one thread block's shared memory: affine-scaling interior point fixed 5 iterations + cuSolverDx posv, cu… (`single-block-lp-solver-in-smem`)

- Category: `linear-algebra`
- Bottleneck: `host-sync`, `latency-bound`, `launch-overhead`
- Repositories: 1

Also known as: Load a small LP (constraints NC and variables NV as compile-time constants) into one thread block's shared memory and solve with a fixed 5 iterations of affine-scaling interior point + cuSolverDx posv and cuBLASDx GEMM

## Cases

### [deepseek-ai/LPLB](../../analyses/deepseek-ai__LPLB.md)

- Evidence: [lplb/resources/csrc-tmpl/minilp.cu · kernel_solve, smem_variables, gaussian_elimination_solve, matmulNT](https://github.com/deepseek-ai/LPLB/blob/0490f79452f7ef277e814449600b1b1dd4c663b3/lplb/resources/csrc-tmpl/minilp.cu)
- Effect: claim: Intra-node solve about 100 us; source: README.md; conditions: Cube8P2E, Hopper
- Use in training: Solve small per-step optimization problems (allocation, scheduling) inside one GPU block instead of on the host, eliminating host sync. The trick is making problem size a compile-time constant so it fits entirely in shared memory.
- Pitfalls: Fixed 5 iterations; if the convergence check (d_max<0.1 etc.) fails, avail_flag=false and the original assignment is used.
- Pitfalls: Balances token counts only; ignores nonlinearity of grouped GEMM time (README limitation).
- Pitfalls: Can be worse than EPLB under extreme global imbalance.

```
constexpr int NC = GROUP_SIZE + GROUP_SIZE * DUP_PER_RANK;
constexpr int NV = GROUP_SIZE * DUP_PER_RANK * 2 + GROUP_SIZE + 2;
struct smem_variables { float a[NC][NV]; float ax2a[NC][NC]; float x[NV]; ... };
for (int step = 0; step < 5; step++) {
  matmulNT<NC, NC, NV>(ax2[0], a[0], ax2a[0]);
  ... alpha = 0.999 / d_max; x[j] *= 1 - alpha * d[j];
```

