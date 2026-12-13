# vwxyzjn/cleanrl — single-file reference RL implementations

## Overview
One file per algorithm. Files to look at for speedups:
- `ppo_atari_envpool_xla_jax_scan.py`: envpool XLA + `jax.lax.scan` rollout, GAE and update
- `ppo_atari_multigpu.py`: flattened gradients, a single all_reduce
- `ppo_continuous_action_isaacgym.py`: GPU-resident buffers
- `pqn.py`: LayerNorm + Q(λ), no replay buffer

## Speed claims
| Source | Content |
|---|---|
| docs/rl-algorithms/ppo.md | multigpu is about 30% faster than ppo_atari (same sample efficiency) |
| docs/rl-algorithms/ppo.md | the scan version has similar training time and much less compile time |

## Techniques
1. **xla-custom-call-env**: turn the env into a jax function with `handle, recv, send, step_env = envs.xla()`.
2. **scan-rollout-compile-time**: rollout, GAE (reverse scan), epochs and minibatches all in scan. A Python-loop jit unrolls and compiles for a long time.
3. **flat-grad-single-allreduce**: cat the gradients → one all_reduce → view_as back.
```python
all_grads = torch.cat(all_grads_list)
dist.all_reduce(all_grads, op=dist.ReduceOp.SUM)
```
4. **gpu-resident-rollout**: use IsaacGym torch tensors as is, with the statistics wrapper and randperm also on the device.
5. **layernorm-pqn-no-replay**: PQN: stabilize with LayerNorm, without a target network or replay.

## Verification
Training curves are compared with the original implementation at the same hyperparameters (Open RL Benchmark). SPS is recorded every iteration.

## Sources
- https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_atari_envpool_xla_jax_scan.py
- https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_atari_multigpu.py
- https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_continuous_action_isaacgym/ppo_continuous_action_isaacgym.py
- https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/pqn.py
- https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/docs/rl-algorithms/ppo.md
