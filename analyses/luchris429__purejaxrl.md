# luchris429/purejaxrl — the whole training in one jit

## Overview
`make_train(config)` → `train(rng)` pure function. Update, rollout, GAE, epochs and minibatches including the environment (gymnax/brax) are all lax.scan.

## Speed claims
| Source | Content |
|---|---|
| README | Over 1000x versus a PyTorch implementation when many agents run in parallel |
| README | 10x versus CleanRL without vectorization |

## Techniques
1. **jit-whole-step** — [ppo.py](https://github.com/luchris429/purejaxrl/blob/31756b197773a52db763fdbe6d635e4b46522a73/purejaxrl/ppo.py) `jax.jit(make_train(config))`.
2. **vmap-over-seeds-hparams**: `jax.jit(jax.vmap(make_train(config)))(rngs)`: fills an idle GPU with a seed axis using small RL models.
3. **masked-episode-stats**: [wrappers.py](https://github.com/luchris429/purejaxrl/blob/31756b197773a52db763fdbe6d635e4b46522a73/purejaxrl/wrappers.py) LogWrapper accumulates statistics by done multiplication.
4. **device-callback-logging** — `jax.debug.callback`.

## Use in training
With a small policy + GPU simulation, do a hyperparameter search with a single vmap instead of running sequentially.

## Sources
- https://github.com/luchris429/purejaxrl/blob/31756b197773a52db763fdbe6d635e4b46522a73/purejaxrl/ppo.py
- https://github.com/luchris429/purejaxrl/blob/31756b197773a52db763fdbe6d635e4b46522a73/purejaxrl/wrappers.py
- https://github.com/luchris429/purejaxrl/blob/31756b197773a52db763fdbe6d635e4b46522a73/README.md
