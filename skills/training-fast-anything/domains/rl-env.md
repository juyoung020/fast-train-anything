# RL training (rollout + update)

Contract fields: `../contract-shape.md`. One `fta_step` = one iteration = one kernel: the env steps run as `loop: t_len` and the update epochs and minibatches inside the same kernel, with grid syncs between dependent phases.

First-design rules (each measured on CartPole PPO: 74x to 110x over the CPU reference in three repair rounds; put them in the first design):
- Rollout is a serial chain of env steps; keep only the action-dependent part after the per-step barrier. Done flags, rewards, episode stats and observation stores that do not depend on the sampled action run before it, on warps that would otherwise wait.
- Idle warps pre-draw the step's random numbers (sampling uniforms, reset values) into shared memory ahead of the barrier.
- Sampling compares in the narrowest type that gives the same action as the reference (check it in L1), not f64 by default.
- Reductions over parameters (gradient norm, loss sums): each owning block writes a partial sum; every block then reads the partials, never the whole row.
- 0 bytes of register spill in every kernel; split per-thread work before adding registers.
- Fewer grid syncs is not a goal in itself: an extra sync (~0.5 us) beats doubling L2 reads. Estimate both before choosing.

Pitfalls:
- `done` handling: the reference may reset before or after recording obs; L1 at the reset step catches it — check `step_fns` order in the spec.
- Bootstrap value: row `t_len` of `obs_buf`/`val_buf` is the next observation, not a copy of the last one.
- Minibatch permutation is an RNG site; under verification it is injected, so index with it exactly.
- Host sync in the rollout loop (logging, early stop) defeats the graph: stage stats on device, copy once per iteration.
- Actions and indices compare exactly; a single flipped sampled action diverges the rollout — check the logits first.
