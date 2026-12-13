# Global FP64/FP32 switch for dense matrix precision (sgetrf saves memory and time) (`switchable-matrix-precision`)

- Category: `precision`
- Bottleneck: `fp64-throughput`, `memory-capacity`
- Repositories: 1

Also known as: Global FP64/FP32 switch of dense-matrix precision (sgetrf saves memory and time)

## Cases

### [techwinder/flow5](../../analyses/techwinder__flow5.md)

- Evidence: [flow5-lib/analysis3d/panelanalysis.cpp · s_bDoublePrecision / allocateMatrix (m_aijd vs m_aijf) / LUfactorize (dgetrf_ vs sgetrf_)](https://github.com/techwinder/flow5/blob/66031cf70c57454f56dd2be7add6d682f87eedd1/flow5-lib/analysis3d/panelanalysis.cpp)
- Use in training: Halve memory for large dense systems with an FP32 factorization, and supplement with mixed-precision-refinement if accuracy is insufficient.
- Pitfalls: The FP32 path copies the right-hand side to float and back to double - takes the accuracy loss as is, without iterative refinement

