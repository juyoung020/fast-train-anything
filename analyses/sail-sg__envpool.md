# sail-sg/envpool — a C++ thread-pool batched environment pool

## Overview
An environment execution engine that reimplements gym-style environments in C++ and runs thousands of them with a thread pool inside one process. The pipeline is
"batched actions → lock-free action queue → worker threads → state buffer queue (preallocated batch arrays)". It connects to Python through pybind11 and to JAX through an XLA custom call.

## Speed claims
| Source | Device | Value | Note |
|---|---|---|---|
| README | DGX-A100 256 cores | Atari 1,069,922 FPS (numa+async) | 14.9x gym.vector_env |
| README | DGX-A100 256 cores | MuJoCo about 3M steps/s | 19.6x |
| README | Laptop 12 cores | Atari async 49,439 FPS | 3.1x |
| README table | 256 cores | sync 427,851 → async 891,286 FPS | Effect of asynchronous partial batches |

## Techniques
### 1. Asynchronous partial batch (async-partial-batch-recv)
- Bottleneck: episode and step times differ per env, so you wait for the slowest env (straggler).
- Implementation: if `num_envs > batch_size`, `is_sync_=false`. The state buffer queue assigns slots "in order of completion" with `alloc_count_.fetch_add(1)/batch_`, returning as soon as batch_size are filled ([async_envpool.h](https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/async_envpool.h), [state_buffer_queue.h](https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/state_buffer_queue.h)).
- Effect: about 2.1x over sync at 256 cores (README table).
- Pitfall: the returned env_ids are shuffled, so the rollout buffer must be indexed by env_id.
- Use in training: num_envs = 2×batch, overlapping policy inference with environment steps (double buffering).

### 2. Lock-free queues (lockfree-action-state-queues)
```cpp
uint64_t pos = alloc_ptr_.fetch_add(action.size());
for (i...) queue_[(pos + i) % queue_size_] = action[i];
sem_.signal(action.size());
```
The state buffer holds (player offset<<32 | shared offset) in a single 64-bit atomic variable and reserves both offsets at once with a single `fetch_add(num_players<<32|1)` ([state_buffer.h](https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/state_buffer.h)). The last Done raises a semaphore to wake the Wait.

### 3. Writing directly into batch slots (write-into-batch-slot)
Workers write directly into `WritableSlice` (a view of one row of the batch array), so there is no stack/concat copy. A completed buffer is handed over whole and swapped with a new buffer prepared in advance by a background thread, taking allocation off the hot path.

### 4. Core pinning and NUMA (thread-affinity-pinning)
`pthread_setaffinity_np` pins workers to cores, and `benchmark/numa_test.sh` runs one process per node with `numactl --cpunodebind --membind`. 256 cores 891K → 1.07M FPS.

### 5. XLA custom call (xla-custom-call-env)
`XlaSend/XlaRecv` in [xla.h](https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/xla.h) registers send/recv as XLA operations → called inside a `jax.jit` rollout loop. For GPU buffers use `CopyDeviceToHostAsync`.

### 6. Auto-reset inside the worker (auto-reset-in-worker)
`reset = force_reset || env->IsDone()`: removes the done-handling branch from the training code.

## Verification and measurement
- googletest unit tests (queues, buffers), per-environment comparison tests against the original (`*_env_test.cc`).
- Compared with for-loop, subprocess and Sample-Factory on the same machine with scripts under benchmark/.

## Anti-patterns
- The generic ThreadPool was slow, so it was replaced with a dedicated worker loop (comment). The allocation of future and task objects in a general thread pool becomes a per-step cost.

## Sources
- https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/async_envpool.h
- https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/action_buffer_queue.h
- https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/state_buffer.h
- https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/state_buffer_queue.h
- https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/xla.h
- https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/benchmark/numa_test.sh
