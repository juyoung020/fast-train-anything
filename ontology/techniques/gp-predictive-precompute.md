# Precompute factorizations (Cholesky etc.) for GP prediction once after training, fix them under jit, reuse across tens of thousands of acquisition evaluations (`gp-predictive-precompute`)

- Category: `linear-algebra`
- Bottleneck: `algorithmic-complexity`, `recompilation`
- Repositories: 1

Also known as: Precompute decompositions needed for GP prediction (Cholesky etc.) once right after fitting, fix them under jit, and reuse across tens of thousands of acquisition evals

## Cases

### [google/vizier](../../analyses/google__vizier.md)

- Evidence: [vizier/_src/algorithms/designers/gp_bandit.py · eqx.filter_jit(model.precompute_predictive)](https://github.com/google/vizier/blob/e2831ef6b072508e2943fee447198cc7dc7b57a9/vizier/_src/algorithms/designers/gp_bandit.py)
- Use in training: Avoid O(n³) decomposition on every repeated surrogate prediction (GP version of factor-apply separation).

