# Small-block (nVar 4-6) sparse GPU kernels pack several rows per block (~128 threads) to remove idle warp lanes and low occupancy (`batched-rows-per-block-spmv`)

- Category: `registers-occupancy`
- Bottleneck: `low-occupancy`, `uncoalesced-access`
- Repositories: 1

Also known as: In small-block (nVar 4-6) sparse-matrix GPU kernels, bundle several rows per block (~128 threads) to remove idle warp lanes and low occupancy

## Cases

### [su2code/SU2](../../analyses/su2code__SU2.md)

- Evidence: [Common/src/linear_algebra/CSysMatrixGPU.cu · BlockLDU_SpMV_kernel / ApplyJacobiPreconditionerKernel](https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/src/linear_algebra/CSysMatrixGPU.cu)
- Use in training: For GPU environment kernels with small per-entity state, pack several entities into one block instead of one block per entity to raise occupancy
- Pitfalls: The thread -> (row, variable) mapping is nVar-strided so not fully stride-1 (partial coalescing) - a trade-off gained without shared memory

```
nVar is typically ~4-6, so one-row-per-block leaves most of a warp's lanes permanently idle
and caps occupancy at a few resident (mostly-empty) warps per SM, well before DRAM bandwidth is the limit.
constexpr unsigned long targetThreadsPerBlock = 128;
const auto rowsPerBlock = std::max<unsigned long>(1, targetThreadsPerBlock / nVar);
```

