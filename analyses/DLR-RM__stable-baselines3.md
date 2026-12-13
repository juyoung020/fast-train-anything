# DLR-RM/stable-baselines3

## Overview
The most widely used PyTorch RL algorithm implementations. Correctness and reproducibility come first, so performance engineering is minimal. From the training-speedup viewpoint: the "device selection principle", "buffer memory saving", and an anti-pattern (NumPy GAE loop). relevance: partial.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| SBX "up to 20x times" | docs/guide/sbx.md | External tweet, conditions unknown |

## Techniques
1. **Small MLP on CPU** (cpu-for-small-mlp-policy, new): `on_policy_algorithm.py` warning message (issue #1245).
2. **Timeout bootstrap** (timeout-bootstrap, new): `collect_rollouts`: if `TimeLimit.truncated`, add γV(terminal_obs) to the reward.
3. **next_obs deduplication** (next-obs-dedup-replay, new): `buffers.py` `optimize_memory_usage`.
4. **no_grad rollout** (partial application of no-host-sync).

## Anti-patterns
- `RolloutBuffer.compute_returns_and_advantage`: `for step in reversed(range(self.buffer_size))` NumPy loop. Contrast with TorchRL's conv1d GAE.

## Sources
- https://github.com/DLR-RM/stable-baselines3/blob/928637704bac7a3334a82c5f01b5f022d514384c/stable_baselines3/common/on_policy_algorithm.py
- https://github.com/DLR-RM/stable-baselines3/blob/928637704bac7a3334a82c5f01b5f022d514384c/stable_baselines3/common/buffers.py
- https://github.com/DLR-RM/stable-baselines3/blob/928637704bac7a3334a82c5f01b5f022d514384c/docs/guide/sbx.md
