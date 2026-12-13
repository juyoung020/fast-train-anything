# Submit sampled-policy rollouts as thread pool jobs, reusing mjData per WorkerId (`threadpool-parallel-rollouts`)

- Category: `cpu-parallel`
- Bottleneck: `memory-roundtrip`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Submit sampled-policy rollouts as tasks to the thread pool, reusing mjData per WorkerId

## Cases

### [google-deepmind/mujoco_mpc](../../analyses/google-deepmind__mujoco_mpc.md)

- Evidence: [mjpc/planners/sampling/planner.cc · SamplingPlanner::Rollouts](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/planners/sampling/planner.cc), [mjpc/threadpool.h · ThreadPool::Schedule / WaitCount / WorkerId](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/threadpool.h)
- Use in training: CPU-sim RL/ES rollouts parallelize allocation-free with a thread pool plus per-thread sim state reuse.
- Pitfalls: mjData count equals thread count, not rollout count (ResizeMjData(model, pool.NumThreads()))
- Pitfalls: copying the shared nominal policy uses shared_lock

```
pool.Schedule([...]() {
  s.candidate_policy[i].CopyFrom(s.policy, s.policy.num_spline_points);
  if (i != 0) s.AddNoiseToPolicy(time, i);
  s.trajectory[i].Rollout(sample_policy_i, task, model, s.data_[ThreadPool::WorkerId()].get(), ...);
});
pool.WaitCount(count_before + num_trajectory);
```

