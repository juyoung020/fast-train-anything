# Denys88/rl_games — PPO/SAC for GPU simulators

## Overview
The trainer used as standard in IsaacGym/IsaacLab/MJLab. One process receives thousands of env tensors and does rollout, GAE and updates on the GPU.

## Speed claims
| Source | Content |
|---|---|
| README | torch.compile 10-40% (later default off) |
| README | MicroDuck: rsl-rl final level in 16 min → 3 min |
| README | 3-4x over ray with envpool support |

## Techniques
1. **triton-gae-kernel**: [gae_kernel.py](https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/rl_games/triton_kernels/gae_kernel.py): one program per (env, value) scans backward over the horizon. Kernel launches per time step go from H to 1. Estimated: because each program handles scalars, lane utilization is low (PufferLib's thread-per-row + 16B load is denser).
2. **same-autocast-rollout-update**: bf16 rounds the policy mean by up to 0.4%, giving KL noise of 0.01-0.03 per update at small σ. Same autocast for rollout and update, TF32 by default ([a2c_common.py](https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/rl_games/common/a2c_common.py)).
3. **grad-scaler-skip-detect-no-sync**: detects steps skipped due to scale reduction.
4. Choice of **flat-grad-single-allreduce / DDP**.
5. **running-stats-delta-merge**: normalization statistics are merged by summing only deltas, FP64 buffer. Re-summing the full running total causes a count-explosion bug (comment).
6. **gpu-resident-rollout**: no numpy round trip when observations are tensors.
7. **unit-norm-weight-projection**: FlashSAC weight re-projection ([flash_sac_network.py](https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/rl_games/algos_torch/flash_sac_network.py)).

## Verification
tests/test_triton_gae.py (Triton vs loop), benchmarks/bench_triton_gae.py.

## Anti-patterns
Regression of torch.compile default on → off (README).

## Sources
- https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/rl_games/triton_kernels/gae_kernel.py
- https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/rl_games/common/a2c_common.py
- https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/rl_games/algos_torch/flash_sac_network.py
- https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/README.md
