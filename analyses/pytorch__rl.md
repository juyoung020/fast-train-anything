# pytorch/rl (TorchRL) — PyTorch's official RL library

## Overview
TensorDict-based environments, collectors, replay and losses. Speedup points are ParallelEnv synchronization, a GPU segment tree, and vectorized GAE.

## Techniques
1. **shm-flag-spin-wait**: [batched_envs.py](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/envs/batched_envs.py) `_wait_for_workers`: spin-polls the `mp.RawArray("b")` completion flag, checking timeout and liveness every 65536 iterations. Comment: "Eliminates futex syscalls from mp.Event on the critical path".
2. **thread-oversubscription-guard**: parent torch threads = total − number of workers, workers use num_sub_threads.
3. **shared-memory-index-passing**: a shared TensorDict buffer + pipes carry only commands.
4. **conv1d-gae**: [functional.py](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/objectives/value/functional.py) `_fast_vec_gae`: after splitting and padding trajectories, a γλ geometric filter via conv1d.
5. **gpu-segment-tree-per**: [cuda_segment_tree.cu](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/csrc/cuda_segment_tree.cu): a thread per lower-bound search query. However, leaf setting is single-threaded and updates recompute the whole tree level by level (anti-pattern candidate).

## Sources
- https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/envs/batched_envs.py
- https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/objectives/value/functional.py
- https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/objectives/value/utils.py
- https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/csrc/cuda_segment_tree.cu
