# Choose neighbor list format: Dense ([N,max]) / Sparse (pair list) / OrderedSparse (i<j half) (`neighbor-format-dense-sparse`)

- Category: `memory-layout`
- Bottleneck: `memory-bandwidth`, `memory-capacity`
- Repositories: 1

Also known as: Choose neighbor list format among Dense ([N,max]) / Sparse (pair list) / OrderedSparse (i<j half)

## Cases

### [jax-md/jax-md](../../analyses/jax-md__jax-md.md)

- Evidence: [jax_md/partition.py · NeighborListFormat](https://github.com/jax-md/jax-md/blob/a279379b55110a9a9cb29957b9775ad7da8dbe90/jax_md/partition.py)
- Use in training: If pair interactions are symmetric, OrderedSparse halves compute and memory
- Pitfalls: Sparse needs segment_sum scatter (atomics/sorting cost on accelerators)

