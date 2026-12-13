# HAPOD: tree-partitioned snapshots for parallel, incremental POD compression (`hierarchical-approximate-pod`)

- Category: `model-reduction`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`
- Repositories: 1

Also known as: HAPOD - split snapshots in a tree structure and compress POD in parallel and incrementally

## Cases

### [pymor/pymor](../../analyses/pymor__pymor.md)

- Evidence: [src/pymor/algorithms/hapod.py · Node / hapod](https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/algorithms/hapod.py)
- Use in training: Build the basis by distributed and streaming POD from rollout snapshots that do not fit in memory.
- Pitfalls: The tolerance of each node must be allocated by tree depth to guarantee the overall error

