# Sweep the kinematic tree level by level with 8 lanes per env processing one level's links in parallel (`tree-level-parallel-sweep`)

- Category: `kernel-structure`
- Bottleneck: `latency-bound`, `load-imbalance`
- Repositories: 1

Also known as: Sweep the kinematic tree level by level, with 8 lanes per env processing one level's links in parallel

## Cases

### [Genesis-Embodied-AI/Genesis](../../analyses/Genesis-Embodied-AI__Genesis.md)

- Evidence: [genesis/engine/solvers/rigid/data.py · RigidConfig.level_sweep_n_lanes = 8](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/data.py), [genesis/engine/solvers/rigid/rigid_solver.py · enable_level_sweep](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/rigid_solver.py)
- Use in training: Turn the parent→child sequential dependency of FK/inverse dynamics into level-wise parallelism
- Pitfalls: narrow levels idle lanes and wide levels serialize — compromise of 4 envs per block (comment)

