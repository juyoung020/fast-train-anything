# Incrementally update the distance matrix from changed coordinates only in local search (`incremental-distance-update`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Incrementally update the distance matrix using only the coordinates changed in local search

## Cases

### [the-dual-space/pysampling](../../analyses/the-dual-space__pysampling.md)

- Evidence: [src/pysampling/algorithms/lhs.py · maximin_swap](https://github.com/the-dual-space/pysampling/blob/e509d965bc01fdca76443475c8c714e09ee55817/src/pysampling/algorithms/lhs.py)
- Effect: claim: One swap O(n_points·n_dim) -> O(n_points), independent of dimension; source: src/pysampling/algorithms/lhs.py; conditions: Morris-Mitchell in-column swap
- Use in training: If rewards and observations have pairwise distances (multi-agent proximity, etc.), avoid O(N^2) recomputation with an incremental method that updates only the rows of moved entities.
- Pitfalls: Commit the cache only when accepted (update the D2 row and column together when after<=before)

```
# Only coordinate j of a and b changes, so each squared distance
# updates from its cached value via that one coordinate (O(n)).
new_a = D2[a] + (vb - col) ** 2 - (va - col) ** 2
new_b = D2[b] + (va - col) ** 2 - (vb - col) ** 2
new_a[b] = new_b[a] = D2[a, b]  # the a-b distance is invariant
```

