# Converged entities drop out, only the rest continue (`per-entity-early-exit`)

- Category: `divergence`
- Bottleneck: `algorithmic-complexity`, `launch-overhead`, `low-occupancy`, `tail-latency`
- Repositories: 3

Also known as: Drop finished drones from the index subset and integrate only the remaining drones / Links below a velocity threshold for 10 consecutive steps hibernate (computation skipped) / Once remaining worlds fit megakernel resident capacity, hand off to a one-block-per-world megakernel and loop inside the kernel; "does not wait for the slowest world"

## Cases

### [Genesis-Embodied-AI/Genesis](../../analyses/Genesis-Embodied-AI__Genesis.md)

- Evidence: [genesis/engine/solvers/rigid/rigid_solver.py · _use_hibernation](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/rigid_solver.py)
- Use in training: Skip computation of resting objects in manipulation scenes where many objects are idle
- Pitfalls: off in differentiable mode (iteration recording needs all links)

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- Evidence: [mujoco_warp/_src/solver.py · _megakernel_round / _megakernel_capacity / _solve_megakernel](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/solver.py)
- Use in training: Remove tail latency in batched solvers whose convergence iteration counts differ per world
- Pitfalls: Megakernel unsupported with sleep, deterministic mode, DISCRETE integration, sparse elliptic (_megakernel_supported)

```
MEGAKERNEL_THREADS_PER_SM = 512   # 16 blocks x 32 → 128 regs/thread; unlimited gives 255 regs, half the blocks
return block_size * min_grid_size // _megakernel_block_dim(m, d)   # number of resident worlds
```

### [spencerfolk/rotorpy](../../analyses/spencerfolk__rotorpy.md)

- Evidence: [rotorpy/simulate.py · simulate_batch](https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/rotorpy/simulate.py), [rotorpy/vehicles/multirotor.py · BatchedMultirotor.step](https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/rotorpy/vehicles/multirotor.py)
- Use in training: Exclude dead entities from computation in a batch of asynchronously terminating episodes (but for GPU training the mask approach is better)
- Pitfalls: np.nonzero + fancy indexing (gather/scatter) happens every step, causing host synchronization on the GPU
- Pitfalls: Records of finished drones are filled with NaN

```
running_idxs = np.nonzero(np.logical_not(done))[0]
state.append(vehicles.step(state[-1], control[-1], t_step, idxs=running_idxs.flatten()))
```

