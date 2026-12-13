# Find contact-connected islands and dispatch per-island constraint solves to a thread pool (`per-island-parallel-solve`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `load-imbalance`
- Repositories: 1

Also known as: Find contact-connected islands and distribute per-island constraint solves to the thread pool

## Cases

### [google-deepmind/mujoco](../../analyses/google-deepmind__mujoco.md)

- Evidence: [src/engine/engine_island.c · mj_island (mj_dsuMerge union-find, mj_floodFill)](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/src/engine/engine_island.c)
- Use in training: Solve independent object groups separately to shrink matrix size/iterations and parallelize
- Pitfalls: No parallel gain if there is one large island

