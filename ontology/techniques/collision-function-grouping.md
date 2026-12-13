# Group geom pairs by key (type1, type2, mesh size, etc.) and vmap per collision function (`collision-function-grouping`)

- Category: `contact-collision`
- Bottleneck: `branch-divergence`, `memory-capacity`, `recompilation`
- Repositories: 1

Also known as: Group geom pairs by (type1, type2, mesh size etc.) and vmap per collision function, per-function contact caps (max_contact_points, max_geom_pairs)

## Cases

### [google-deepmind/mujoco](../../analyses/google-deepmind__mujoco.md)

- Evidence: [mjx/mujoco/mjx/_src/collision_driver.py · _geom_groups](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/mjx/mujoco/mjx/_src/collision_driver.py), [mjx/mujoco/mjx/_src/collision_driver.py · make_condim](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/mjx/mujoco/mjx/_src/collision_driver.py)
- Use in training: Branch-free per-type batching in scenes with mixed collision pair types, static shapes via caps
- Pitfalls: Pairs/contacts beyond the cap are truncated, SAT on large meshes is slow (convex meshes of about 32 or fewer points recommended, seed note)

