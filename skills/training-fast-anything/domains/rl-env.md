# RL training (rollout + update)

Contract shape: `examples/cartpole-native/native/contract.yaml` — modules `sim` (step + reset + reward), `obs`, `policy` (forward for rollout, forward/backward for training), `algo` (GAE, minibatch gather, loss, optimizer), `datapath` (logging stage). One `fta_step` = one iteration; `order` repeats the env step `t_len` times and the update `epochs·n_mb` times inside one graph.

Pitfalls:
- `done` handling: the reference may reset before or after recording obs; L1 at the reset step catches it — check `step_fns` order in the spec.
- Bootstrap value: row `t_len` of `obs_buf`/`val_buf` is the next observation, not a copy of the last one.
- Minibatch permutation is an RNG site; under verification it is injected, so index with it exactly.
- Host sync in the rollout loop (logging, early stop) defeats the graph: stage stats on device, copy once per iteration.
- Actions and indices compare exactly; a single flipped sampled action diverges the rollout — check the logits first.
