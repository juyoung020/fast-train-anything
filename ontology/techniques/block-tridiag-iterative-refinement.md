# Residual-based iterative refinement of the condensed block tridiagonal solve (`block-tridiag-iterative-refinement`)

- Category: `linear-algebra`
- Bottleneck: `ill-conditioning`, `numerical-drift`
- Repositories: 1

Also known as: Residual-based iterative refinement on the condensed block-tridiagonal solution

## Cases

### [Simple-Robotics/aligator](../../analyses/Simple-Robotics__aligator.md)

- Evidence: [include/aligator/gar/parallel-solver.hxx · // iterative refinement (blockTridiagMatMul, blockTridiagRefinementStep)](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/gar/parallel-solver.hxx)
- Use in training: Remove numerical error from parallel factorization with a few refinement steps reusing the existing factorization to keep accuracy
- Pitfalls: Buffer management that swaps the diagonal/subdiagonal is needed to preserve the factorization result

```
for (uint i = 0; i < maxRefinementSteps; i++) {
  blockTridiagMatMul<ArMat>(sub, diag, super, kkt_sol_view, err_rhs_view, -1.0);
  condensedErr *= -1;
  if (math::infty_norm(condensedErr) <= condensedThreshold) return true;
  blockTridiagRefinementStep<ArMat>(upFacs, super, ldlt, err_rhs_view);
  condensedKktSolution += condensedErr; }
```

