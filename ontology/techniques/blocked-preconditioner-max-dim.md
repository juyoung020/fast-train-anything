# Split large parameters into max_preconditioner_dim blocks and merge small dims (merge_small_dims) (`blocked-preconditioner-max-dim`)

- Category: `optimizer-design`
- Bottleneck: `algorithmic-complexity`, `load-imbalance`, `memory-capacity`
- Repositories: 1

## Cases

### [facebookresearch/optimizers](../../analyses/facebookresearch__optimizers.md)

- Evidence: [distributed_shampoo/utils/shampoo_utils.py · merge_small_dims](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/utils/shampoo_utils.py), [distributed_shampoo/utils/shampoo_utils.py · multi_dim_split](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/utils/shampoo_utils.py)
- Use in training: Group preconditioning of huge layers into fixed-size blocks for predictable compute and memory.
- Pitfalls: README: too small means kernel latency, too large means O(n³) inverse roots and load imbalance — 1024-8192 recommended, multiples of 2
- Pitfalls: Raising dim increases memory for vectors, decreases it for order-3+ tensors

