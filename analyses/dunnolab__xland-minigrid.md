# dunnolab/xland-minigrid — JAX meta-RL grid environments

## Overview
XLand-style rule and goal combination tasks in JAX. README: 2^16 envs on a single GPU, millions of steps per second (qualitative).

## Techniques
1. **encoded-task-switch**: [rules.py](https://github.com/dunnolab/xland-minigrid/blob/0d306d1414dcb6e451358d94e7d9a91879462ee1/src/xminigrid/core/rules.py): rules = integer arrays, `lax.switch` decoding in a scan. Author comment: under vmap all rules are evaluated, which is very expensive.
2. **pregenerated-task-bank**: [benchmarks.py](https://github.com/dunnolab/xland-minigrid/blob/0d306d1414dcb6e451358d94e7d9a91879462ee1/src/xminigrid/benchmarks.py): millions of tasks are pregenerated into a bz2 pickle.
3. **measure-warmup-batch-sync**: [benchmark_xland.py](https://github.com/dunnolab/xland-minigrid/blob/0d306d1414dcb6e451358d94e7d9a91879462ee1/scripts/benchmark_xland.py): compilation separated + block_until_ready + timeit.repeat.
4. **pad-dynamic-slice-view**: view slice + visibility mask (double scan, expensive because it is sequential).

## Sources
- https://github.com/dunnolab/xland-minigrid/blob/0d306d1414dcb6e451358d94e7d9a91879462ee1/src/xminigrid/core/rules.py
- https://github.com/dunnolab/xland-minigrid/blob/0d306d1414dcb6e451358d94e7d9a91879462ee1/src/xminigrid/benchmarks.py
- https://github.com/dunnolab/xland-minigrid/blob/0d306d1414dcb6e451358d94e7d9a91879462ee1/src/xminigrid/core/observation.py
- https://github.com/dunnolab/xland-minigrid/blob/0d306d1414dcb6e451358d94e7d9a91879462ee1/scripts/benchmark_xland.py
