# Apply Hessian diagonal preconditioning only to the two-loop center (H0); otherwise gamma scaling (`preconditioned-two-loop-center`)

- Category: `gradient-based`
- Bottleneck: `ill-conditioning`, `iteration-count`
- Repositories: 1

Also known as: Apply the Hessian-diagonal preconditioner only at the center (H0) of the two-loop recursion, falling back to gamma scaling if absent

## Cases

### [PatWie/CppNumericalSolvers](../../analyses/PatWie__CppNumericalSolvers.md)

- Evidence: [include/cppoptlib/solver/lbfgs.h · Preconditioner for the two-loop recursion](https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/include/cppoptlib/solver/lbfgs.h)
- Use in training: When using a diagonal scale in a quasi-Newton update, put it only in the initial approximation.
- Pitfalls: Preconditioning the starting vector too mixes spaces with the stored s,y and breaks the recursion

```
// Crucially, do NOT precondition the starting vector of the recursion:
// the stored `(s_k, y_k)` pairs live in the unpreconditioned space
// ... the usual Cholesky-style scalar `scaling_factor_` is used as `H_0` instead.
```

