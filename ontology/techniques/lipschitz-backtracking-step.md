# Initial γ from a local Lipschitz estimate, backtrack L×2, γ÷2 on descent-condition violation (`lipschitz-backtracking-step`)

- Category: `convergence-control`
- Bottleneck: `ill-conditioning`, `iteration-count`
- Repositories: 1

Also known as: Initial gamma from a local Lipschitz estimate; on descent-condition violation backtrack with L x2, gamma /2

## Cases

### [alphaville/optimization-engine](../../analyses/alphaville__optimization-engine.md)

- Evidence: [rust/src/core/panoc/panoc_engine.rs · estimate_loc_lip / update_lipschitz_constant](https://github.com/alphaville/optimization-engine/blob/e243d0992ba0b091287199ed8b4d3bc9a63fcf35/rust/src/core/panoc/panoc_engine.rs), [rust/src/lipschitz_estimator.rs · LipschitzEstimator::estimate_local_lipschitz](https://github.com/alphaville/optimization-engine/blob/e243d0992ba0b091287199ed8b4d3bc9a63fcf35/rust/src/lipschitz_estimator.rs)
- Use in training: First-order optimization starting from a local Lipschitz estimate instead of hand-tuning the learning rate.
- Pitfalls: Aborts with an error if cost becomes non-finite during backtracking (non-finite check).

```
while cost_u_half_step > self.lipschitz_check_rhs()
    && it_lipschitz_search < MAX_LIPSCHITZ_UPDATE_ITERATIONS
    && self.cache.lipschitz_constant < max_lipschitz_constant()
{
    self.cache.lbfgs.reset();
    self.cache.lipschitz_constant = self.cache.lipschitz_constant * cast::<T>(2.0);
    self.cache.gamma = self.cache.gamma / cast::<T>(2.0);
```

