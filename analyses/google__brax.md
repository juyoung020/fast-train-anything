# google/brax — JAX physics + fully jitted training loop

## Overview
Analysis centered on the training side (brax/training). A PPO training epoch is pmapped as a single nested scan of "rollout scan → GAE → epochs × minibatch SGD scan".

## Speed claims
README: millions of physics steps per second on a TPU, training in seconds to minutes (qualitative).

## Techniques
1. **jit-whole-step**: [train.py](https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/training/agents/ppo/train.py) `training_epoch` = scan, then pmap again. [acting.py](https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/training/acting.py) `generate_unroll` = scan.
2. **buffer-donation**: reset_fn and training_epoch donate state.
3. **static-args-recompile-guard**: `_strip_weak_type` prevents recompilation caused by weak_type differences.
4. **cached-first-state-autoreset**: [training.py](https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/envs/wrappers/training.py) AutoResetWrapper stores the first state in info and swaps it in with where when done. The true reset is num_resets_per_eval.
5. **substeps-in-kernel**: action_repeat as a scan.
6. **vmap-domain-randomization**: vmap over System fields along the env axis (in_axes).
7. **pmap-pmean-data-parallel**: [gradients.py](https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/training/gradients.py) gradient pmean.

## Measurement
sps is computed after metrics block_until_ready.

## Anti-patterns
Taking x[0] from a new pmap is slow → addressable_shards[0].

## Sources
- https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/training/agents/ppo/train.py
- https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/training/acting.py
- https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/envs/wrappers/training.py
- https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/training/gradients.py
