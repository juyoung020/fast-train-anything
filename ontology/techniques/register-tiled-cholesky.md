# Blocked left-looking Cholesky with 16/32-lane register tiles, storing only the lower triangle packed in shared memory (`register-tiled-cholesky`)

- Category: `linear-algebra`
- Bottleneck: `latency-bound`, `memory-capacity`, `register-pressure`
- Repositories: 1

Also known as: Blocked left-looking Cholesky with 16/32-lane register tiles, storing only the packed lower triangle in shared memory

## Cases

### [Genesis-Embodied-AI/Genesis](../../analyses/Genesis-Embodied-AI__Genesis.md)

- Evidence: [genesis/engine/solvers/rigid/constraint/solver.py · cholesky_tile_size_for](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/constraint/solver.py), [genesis/engine/solvers/rigid/constraint/solver.py · cholesky_packed_tile_shape](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/constraint/solver.py), [genesis/engine/solvers/rigid/constraint/solver.py · func_island_factor_solve (blocked left-looking Cholesky in sh_L)](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/constraint/solver.py)
- Use in training: In Newton solves for robots with tens of joints, one warp per env finishes mass/Hessian factorization in shared memory
- Pitfalls: islands beyond the last size class fall to the global-memory path — that path compiled only when needed
- Pitfalls: if pivot falls below EPS*max(H_ii,EPS), discard the partial factorization and retry up to 12 times with a larger diagonal shift (no floor-value substitution)

```
return 16 if (n_dofs <= 16 or 32 < n_dofs <= 48) else 32   # minimize idle lanes
# stack only lower-triangular blocks, pad 1 column to avoid bank conflicts
return int(n_blocks*(n_blocks+1)//2*n_rows), int(n_rows + 1)
L_kk.cholesky_(0.0); L_kk.solve_triangular_(L_ik)
```

