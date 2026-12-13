# keraJLi/rejax — vmappable JAX RL algorithm library

## Overview
PPO/SAC/DQN/TD3/PQN/IQN. The algorithm object is a flax struct and hyperparameters are pytree leaves, so they can be vmapped.

## Speed claims
README: acceleration plots over cleanRL on an A100 (Hopper, Breakout). Reducing buffers gives additional acceleration through cache efficiency.

## Techniques
1. **vmap-over-seeds-hparams**: [algorithm.py](https://github.com/keraJLi/rejax/blob/d7510951b7a89ca8463cb2a6d18e21750ec454ff/src/rejax/algos/algorithm.py): `learning_rate`, `gamma` is `pytree_node=True`, `total_timesteps` and `eval_freq` are static. [evo_hyperopt.py](https://github.com/keraJLi/rejax/blob/d7510951b7a89ca8463cb2a6d18e21750ec454ff/examples/evo_hyperopt.py) does a double vmap over parameters × seeds.
2. **jax-ring-replay-buffer** — [buffers.py](https://github.com/keraJLi/rejax/blob/d7510951b7a89ca8463cb2a6d18e21750ec454ff/src/rejax/buffers.py) `.at[idx % size].set`.
3. **jit-whole-step**: even the evaluation callback is inside the training loop.

## Pitfalls
Values that determine shapes are static → changing them recompiles. Buffer size × number of vmapped instances = memory.

## Sources
- https://github.com/keraJLi/rejax/blob/d7510951b7a89ca8463cb2a6d18e21750ec454ff/src/rejax/algos/algorithm.py
- https://github.com/keraJLi/rejax/blob/d7510951b7a89ca8463cb2a6d18e21750ec454ff/src/rejax/buffers.py
- https://github.com/keraJLi/rejax/blob/d7510951b7a89ca8463cb2a6d18e21750ec454ff/examples/evo_hyperopt.py
