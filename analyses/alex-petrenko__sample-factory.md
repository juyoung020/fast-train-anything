# alex-petrenko/sample-factory — asynchronous APPO high-throughput RL

## Overview
Runner, rollout workers, inference workers and the learner run as separate processes, and all trajectory and policy-output tensors are preallocated in shared memory. Only (worker, split, buffer index) travels through queues. Designed for maximum throughput on a single machine, and also supports PBT and multiple policies.

## Speed claims
| Source | Value | Notes |
|---|---|---|
| Paper cited in the README | 100,000 FPS | Pixel-observation 3D environment |
| envpool README (another repository) | DGX-A100 Atari 707,494 FPS | Same-hardware comparison table |

## Techniques
1. **double-buffered-sampling**: the worker's envs are divided into `worker_num_splits` splits and inference is requested per split ([rollout_worker.py](https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/sampling/rollout_worker.py)). While one split waits for the GPU response, another split simulates.
2. **shared-memory-index-passing**: `init_tensor` puts `share_memory_()` and BufferMgr puts `slice(i, i+n)` into the queue ([shared_buffers.py](https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/utils/shared_buffers.py)). The initial values are filled with a MAGIC value to make missing initialization easy to find.
3. **dynamic-inference-batching**: the inference worker collects requests for up to 25 ms and then runs forward ([inference_worker.py](https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/sampling/inference_worker.py)). Interval timers separate stack/forward/send.
4. **policy-lag-mask**: `valids & (curr_version - buff.policy_version < max_policy_lag)` + V-trace (ρ̄, c̄ clipping) ([learner.py](https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/learning/learner.py)).
5. **shared-weights-version-poll**: only the policy version integer is read from shared memory, and load_state_dict is called when it changes ([model_sharing.py](https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/utils/model_sharing.py)).
6. **symmetric-ppo-clip**: lower bound 1/(1+ε).

## Use in training
With a CPU simulator + a single-GPU environment, the structure "N environment processes → shared buffers → central GPU inference" is the most standard. For a GPU simulator, keeping everything GPU-resident (the brax/IsaacLab approach) is better than this structure.

## Anti-patterns
- cat fails on mixed-device samples (TODO comment): match the collection and inference devices.

## Sources
- https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/utils/shared_buffers.py
- https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/sampling/inference_worker.py
- https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/sampling/rollout_worker.py
- https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/learning/learner.py
- https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/utils/model_sharing.py
