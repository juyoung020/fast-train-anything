# Lane tid holds rows tid+i*TILE in registers; the owning lane of row j solves and broadcasts (column-oriented forward/back substitution) (`lane-distributed-triangular-solve`)

- Category: `registers-occupancy`
- Bottleneck: `latency-bound`, `memory-roundtrip`
- Repositories: 1

Also known as: Column-oriented forward/back substitution where lane tid holds rows tid+i*TILE in registers and the lane owning row j solves and broadcasts

## Cases

### [Genesis-Embodied-AI/Genesis](../../analyses/Genesis-Embodied-AI__Genesis.md)

- Evidence: [genesis/engine/solvers/rigid/constraint/solver.py · func_island_factor_solve (Column-oriented substitutions on registers)](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/constraint/solver.py)
- Use in training: Small triangular solves in warp registers without shared-memory round trips
- Pitfalls: substitution is inherently sequential and latency-bound — lower bound is 1 broadcast per step + 1 FMA per held row

```
N_DOFS_PER_LANE = qd.static((max_dofs + TILE_DIM - 1) // TILE_DIM)
x = qd.Vector.zero(gs.qd_float, N_DOFS_PER_LANE)   # register array
x_j = su.qd_lane_vector_get(x, j_d_, TILE_DIM) / sh_L[r, c]
x[i] = x[i] - sh_L[r2, c2] * x_j
```

