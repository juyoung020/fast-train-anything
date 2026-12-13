# Split envs into buffer groups; a pthread per group alternates policy forward → D2H → OpenMP env step → H2D (`double-buffered-sampling`)

- Category: `async-pipelining`
- Bottleneck: `host-sync`, `tail-latency`
- Repositories: 2

Also known as: Split a worker's envs into k splits so one split simulates while another waits for inference / Split envs into groups of buffers and have a pthread per group alternate policy forward -> D2H -> OpenMP env step -> H2D

## Cases

### [PufferAI/PufferLib](../../analyses/PufferAI__PufferLib.md)

- Evidence: [src/pufferl.cu · vec_thread_main, env_start (pthread_create per buffer), "#pragma omp parallel for schedule(static)"](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/pufferl.cu)
- Use in training: Overlap GPU inference latency with env steps in CPU environments
- Pitfalls: Accumulate model/copy/env times separately with per-section cudaEvent and clock_gettime

```
#pragma omp parallel for schedule(static) num_threads(vec->num_workers)
for (int i = env_start; i < env_start + env_count; i++) puf_step(&envs[i]);
```

### [alex-petrenko/sample-factory](../../analyses/alex-petrenko__sample-factory.md)

- Evidence: [sample_factory/algo/sampling/rollout_worker.py · RolloutWorker.__init__ (num_splits = cfg.worker_num_splits), advance_rollouts(split_idx)](https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/sampling/rollout_worker.py), [sample_factory/algo/utils/shared_buffers.py · alloc_policy_output_tensors (envs_per_split)](https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/utils/shared_buffers.py)
- Use in training: With CPU sim + GPU policy, split envs into two groups to hide GPU inference latency behind sim time
- Pitfalls: vector_size must be divisible by num_splits

```
self.num_splits = cfg.worker_num_splits
assert self.vector_size % self.num_splits == 0, "Vector size should be divisible by num_splits"
```

