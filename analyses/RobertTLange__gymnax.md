# RobertTLange/gymnax — JAX functional classic RL environments

## Overview
The gym API as pure functions (key, state, action, params). jit/vmap/pmap possible.

## Speed claims (README, A100, 2000 envs, random policy)
| Environment | sec/1M steps | Converted |
|---|---|---|
| CartPole-v1 | 0.05 | 20 million steps/s |
| Breakout-MinAtar | 0.19 | about 5.26 million steps/s |
| Asterix-MinAtar | 0.92 | |

## Techniques
1. **Branch-free auto-reset**: step always computes reset_env and selects with `lax.select(done, …)` ([environment.py](https://github.com/RobertTLange/gymnax/blob/031fcdc2d4eec0601318973014e7660b3ad739de/gymnax/environments/environment.py)). If reset is expensive this is wasteful, so there is a brax-style cache alternative.
2. **vmap over the params argument**: seed axis and parameter axis batched at the same time (meta-RL, domain randomization).
3. **scan rollout + population vmap**: [rollout.py](https://github.com/RobertTLange/gymnax/blob/031fcdc2d4eec0601318973014e7660b3ad739de/gymnax/experimental/rollout.py).

## Sources
- https://github.com/RobertTLange/gymnax/blob/031fcdc2d4eec0601318973014e7660b3ad739de/gymnax/environments/environment.py
- https://github.com/RobertTLange/gymnax/blob/031fcdc2d4eec0601318973014e7660b3ad739de/gymnax/experimental/rollout.py
- https://github.com/RobertTLange/gymnax/blob/031fcdc2d4eec0601318973014e7660b3ad739de/README.md
