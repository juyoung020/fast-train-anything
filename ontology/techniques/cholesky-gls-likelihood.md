# One Cholesky of the correlation matrix + triangular solves and economy QR for concentrated likelihood, with condition number check (`cholesky-gls-likelihood`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `ill-conditioning`
- Repositories: 1

Also known as: Concentrated likelihood with one Cholesky of the correlation matrix + triangular solves and economy QR, with condition-number check

## Cases

### [SMTorg/smt](../../analyses/SMTorg__smt.md)

- Evidence: [smt/surrogate_models/krg_based/likelihood_eval.py · LikelihoodEvaluator.evaluate](https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/surrogate_models/krg_based/likelihood_eval.py)
- Use in training: In GP surrogate training loops, use Cholesky + triangular solves instead of the inverse to get a stable likelihood in a single O(n^3) pass.
- Pitfalls: On Cholesky failure it advises increasing the nugget - caused by duplicate or near-identical samples
- Pitfalls: Explicit inverse R^-1 (is_ri path) loses on cost and stability

```
C = linalg.cholesky(R, lower=True)
Ft = linalg.solve_triangular(C, m.F, lower=True)
Q, G = linalg.qr(Ft, mode="economic")
sv = linalg.svd(G, compute_uv=False); rcondG = sv[-1] / sv[0]
```

