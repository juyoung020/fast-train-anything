# Prune barren nodes and reduce evidence before querying, then run variable elimination as einsum contraction with the opt_einsum greedy path (`prune-then-einsum-contraction`)

- Category: `algo-selection`
- Bottleneck: `algorithmic-complexity`, `python-overhead`
- Repositories: 1

Also known as: Before a query, prune the model by removing irrelevant (barren) nodes and reducing evidence, then turn variable elimination into einsum contraction and compute with an opt_einsum greedy path

## Cases

### [pgmpy/pgmpy](../../analyses/pgmpy__pgmpy.md)

- Evidence: [pgmpy/inference/ExactInference.py · VariableElimination.query](https://github.com/pgmpy/pgmpy/blob/7d66863a2a1ad3d8ba8e8181b6029f67b79bf0ca/pgmpy/inference/ExactInference.py), [pgmpy/inference/base.py · Inference._prune_bayesian_model](https://github.com/pgmpy/pgmpy/blob/7d66863a2a1ad3d8ba8e8181b6029f67b79bf0ca/pgmpy/inference/base.py)
- Use in training: Leave chains of tensor products and sums (many-body interactions, large factor products) to einsum contraction-path optimization instead of hand loops, after first pruning the parts irrelevant to the query.
- Pitfalls: The classical elimination-order heuristics (MinFill etc.) remain as a separate path - only greedy uses the einsum path

```
result_values = contract(*einsum_expr, [var_int_map[var] for var in variables], optimize="greedy")
```

