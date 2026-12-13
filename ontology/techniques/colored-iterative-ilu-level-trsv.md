# GPU-parallel ILU: factorization via dependency-graph coloring + multiple sweeps (iterative convergence), triangular solves via level scheduling (exact in one pass) (`colored-iterative-ilu-level-trsv`)

- Category: `linear-algebra`
- Bottleneck: `algorithmic-complexity`, `launch-overhead`
- Repositories: 1

Also known as: Parallelize ILU factorization on the GPU by dependency-graph coloring + several sweeps (iterative convergence) and triangular solves by level scheduling (exact in one pass)

## Cases

### [su2code/SU2](../../analyses/su2code__SU2.md)

- Evidence: [Common/src/linear_algebra/CSysMatrixGPU.cu · IluFactorColorKernel / IluForwardKernel / IluBackwardKernel](https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/src/linear_algebra/CSysMatrixGPU.cu)
- Use in training: Replacing GPU computation with sequential dependencies (Gauss-Seidel, contact iteration) with colored independent-set sweeps makes the launch count far smaller than the level count
- Pitfalls: The colored sweep is approximate, so the sweep count (ilu_gpu_sweeps) must be set to converge to the exact fixed point

```
colors are true independent sets of the ILU dependency graph ..., so a color's rows can be
processed with zero races in one kernel launch, but ... several sweeps are needed to converge.
The triangular solves are scheduled by level instead ... one pass over the levels, in order, is exact.
```

