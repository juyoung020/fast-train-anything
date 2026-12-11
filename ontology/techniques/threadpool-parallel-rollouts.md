# 샘플 정책 롤아웃을 스레드 풀에 작업으로 던지고 WorkerId 별 mjData 재사용 (`threadpool-parallel-rollouts`)

- 분류: `cpu-parallel`
- 병목: `memory-roundtrip`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [google-deepmind/mujoco_mpc](../../analyses/google-deepmind__mujoco_mpc.md)

- 근거: [mjpc/planners/sampling/planner.cc · SamplingPlanner::Rollouts](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/planners/sampling/planner.cc), [mjpc/threadpool.h · ThreadPool::Schedule / WaitCount / WorkerId](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/threadpool.h)
- 학습에 쓰는 법: CPU 시뮬 기반 RL/ES 롤아웃은 스레드 풀 + 스레드별 시뮬 상태 재사용으로 할당 없이 병렬화.
- 함정: mjData 는 롤아웃 수가 아니라 스레드 수만큼(ResizeMjData(model, pool.NumThreads()))
- 함정: 공유 nominal 정책 복사는 shared_lock

```
pool.Schedule([...]() {
  s.candidate_policy[i].CopyFrom(s.policy, s.policy.num_spline_points);
  if (i != 0) s.AddNoiseToPolicy(time, i);
  s.trajectory[i].Rollout(sample_policy_i, task, model, s.data_[ThreadPool::WorkerId()].get(), ...);
});
pool.WaitCount(count_before + num_trajectory);
```

