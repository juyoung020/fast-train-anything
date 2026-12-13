# Approximate control variates (ACV), MLMC, MFMC: allocate high/low-fidelity sample counts by model cost and covariance to minimize variance under budget (`acv-multifidelity-allocation`)

- Category: `problem-structure`
- Bottleneck: `sample-efficiency`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Approximate control variates (ACV), MLMC, MFMC - allocate high/low-fidelity sample counts by model cost and covariance to minimize variance under a budget

## Cases

### [sandialabs/pyapprox](../../analyses/sandialabs__pyapprox.md)

- Evidence: [packages/pyapprox/src/pyapprox/statest/acv/allocation.py · _build_allocation_result (target_cost, partition_ratios), _clone_estimator_for_torch](https://github.com/sandialabs/pyapprox/blob/0d9acd97c61ba11b478f76059d01031eed6321c5/packages/pyapprox/src/pyapprox/statest/acv/allocation.py), [packages/pyapprox/src/pyapprox/statest/acv/optimization.py · ACV allocation optimization](https://github.com/sandialabs/pyapprox/blob/0d9acd97c61ba11b478f76059d01031eed6321c5/packages/pyapprox/src/pyapprox/statest/acv/optimization.py)
- Use in training: Turn policy evaluation (expected-return estimation) into a control-variate estimate combining a cheap sim (low fidelity) and an expensive sim (high fidelity) to reduce the number of expensive rollouts needed for the same variance.
- Pitfalls: Allocation optimization is replicated onto the torch backend to use autograd gradients - integer sample counts are rounded down to respect the budget
- Pitfalls: If the covariance estimated from pilot samples is inaccurate the allocation goes wrong (inferred)

```
# Floor all partitions to stay within budget, but clamp HF (index 0)
actual_cost = bkd.to_float(bkd.sum(nsamples_per_model * est._costs))
```

