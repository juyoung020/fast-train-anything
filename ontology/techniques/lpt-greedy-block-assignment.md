# Sort blocks by cost descending and assign to the least-loaded rank via heap (LPT); cost is 64B-aligned memory or a dimension polynomial (`lpt-greedy-block-assignment`)

- Category: `multi-device`
- Bottleneck: `load-imbalance`, `straggler`
- Repositories: 1

Also known as: Sort blocks by cost descending, assign each to the least-loaded rank via heap (LPT); cost is 64B-aligned memory or a dimension polynomial

## Cases

### [facebookresearch/optimizers](../../analyses/facebookresearch__optimizers.md)

- Evidence: [distributed_shampoo/utils/shampoo_utils.py · distribute_buffer_sizes](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/utils/shampoo_utils.py), [distributed_shampoo/utils/load_balancing_utils.py · PolynomialComputationalCostModel](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/utils/load_balancing_utils.py)
- Use in training: Minimize slowest-rank time when distributing differently sized work (preconditioning, orthogonalization) across ranks.
- Pitfalls: Memory cost by default, compute cost (sum of per-dim polyval, e.g. n³) optional — use the compute model when inverse-root time dominates

```
for index, block_cost in sorted(enumerate(param_block_costs), key=itemgetter(1), reverse=True):
    min_load, gi = heapq.heappop(allocated_load_sizes)
    heapq.heappush(allocated_load_sizes, (min_load + block_cost, gi))
    param_block_ranks[index] = gi
```

