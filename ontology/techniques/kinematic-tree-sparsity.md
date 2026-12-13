# Exploit kinematic tree sparsity (parent array, subtree sizes) to cut inertia matrix factorization and product cost (`kinematic-tree-sparsity`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Reduce inertia-matrix factorization and product cost with kinematic-tree sparsity (parent array, subtree sizes)

## Cases

### [stack-of-tasks/pinocchio](../../analyses/stack-of-tasks__pinocchio.md)

- Evidence: [include/pinocchio/src/algorithm/cholesky.hxx · cholesky::decompose (nvSubtree_fromRow, parents_fromRow)](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/algorithm/cholesky.hxx)
- Use in training: In multi-joint robot sims, using a factorization that walks only ancestor chains instead of a dense nv x nv factorization turns O(nv^3) into a cost depending on tree depth
- Pitfalls: Closed loops that are not trees need a separate algorithm (loop-constrained-aba)

```
for (int j = model.nv - 1; j >= 0; --j) {
  const int NVT = data.nvSubtree_fromRow[(size_t)j] - 1;
  for (int _i = data.parents_fromRow[(size_t)j]; _i >= 0;
       _i = data.parents_fromRow[(size_t)_i])
```

