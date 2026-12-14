# RL training (rollout + update)

Contract fields: `../contract-shape.md`. One `fta_step` = one iteration = one kernel: the env steps run as `loop: t_len` and the update epochs and minibatches inside the same kernel, with grid syncs between dependent phases.

Pitfalls:
- `done` handling: the reference may reset before or after recording obs; L1 at the reset step catches it — check `step_fns` order in the spec.
- Bootstrap value: row `t_len` of `obs_buf`/`val_buf` is the next observation, not a copy of the last one.
- Minibatch permutation is an RNG site; under verification it is injected, so index with it exactly.
- Host sync in the rollout loop (logging, early stop) defeats the graph: stage stats on device, copy once per iteration.
- Actions and indices compare exactly; a single flipped sampled action diverges the rollout — check the logits first.
