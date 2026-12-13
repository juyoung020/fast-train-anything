# Assemble cells in chunks under a memory cap (`chunked-assembly`)

- Category: `memory-layout`
- Bottleneck: `memory-capacity`, `python-overhead`
- Repositories: 1

Also known as: Assemble cells in bundles under a memory cap

## Cases

### [precise-simulation/featool-multiphysics](../../analyses/precise-simulation__featool-multiphysics.md)

- Evidence: [core/assemblea.m · n_cmax [50000] Max number of cells to assemble for at once (to limit memory consumption)](https://github.com/precise-simulation/featool-multiphysics/blob/1fca801ad3c54cf7e2c90b0bf3c2e21255e4bcef/core/assemblea.m)
- Use in training: When vectorizing a large entity computation all at once would blow up memory, split into fixed-size bundles and vectorize (a batch-size cap)
- Pitfalls: Implementation bodies are not public - confirmed only from header documentation

