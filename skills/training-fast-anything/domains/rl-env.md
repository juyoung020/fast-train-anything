# RL environments
- Usual hotspots: Python `step()` per env, per-step host sync (`.item()`, `.cpu()`), reset handling, observation building, reward code.
- Pillar `sim` then `gpu`: vectorize envs, keep state on the GPU, fuse obs+reward+reset into one kernel, remove host syncs from the rollout loop, CUDA Graph the step.
- Unit = `step(state, action) -> (obs, reward, done)`; record with real rollout inputs (`sampled()` on step) including terminal and reset steps.
- Equivalence: obs/reward floats by dtype policy, `done` and action indices exact. Chaotic dynamics diverge over long rollouts — compare single steps, then judge long runs by training outcome.
