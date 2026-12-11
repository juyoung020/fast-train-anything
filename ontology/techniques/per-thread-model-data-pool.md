# 시간에 따라 바뀌는 모든 것을 mjData 하나에 — 스레드당 mjData 1개, mjModel 은 읽기전용 공유, 동기화 없음, 스레드 수=코어 수·작업 수동 분배 (`per-thread-model-data-pool`)

- 분류: `thread-sync-reduction`
- 병목: `cache-miss`, `load-imbalance`, `lock-contention`, `thread-oversubscription`
- 사용 저장소: 3개

다른 이름: 스레드마다 Model/Data 사본을 둔 풀 + OpenMP static 배치 분배 / 스레드별로 Context 를 지연 복제한 풀 + 정적 parallel-for — 공유 상태·락 없음 / 시간에 따라 바뀌는 모든 것을 mjData 하나에 — 스레드당 mjData 1개, mjModel 은 읽기전용 공유, 동기화 없음, 스레드 수=코어 수·작업 수동 분배

## 사례

### [RobotLocomotion/drake](../../analyses/RobotLocomotion__drake.md)

- 근거: [systems/analysis/batch_eval.cc · BatchEvalUniquePeriodicDiscreteUpdate (context_pool[thread_num] = context.Clone(), StaticParallelForIndexLoop(DegreeOfParallelism(num_threads), ..., ParallelForBackend::BEST_AVAILABLE))](https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/systems/analysis/batch_eval.cc)
- 학습에 쓰는 법: CPU 배치 시뮬/롤아웃에서 환경 상태를 스레드 수만큼만 복제하고 각 스레드가 자기 것만 만지면 뮤텍스가 필요 없다.
- 함정: Context 복제 비용이 평가 1회보다 크면 소배치에서 손해(지연 복제로 완화)

```
std::vector<std::unique_ptr<Context<T>>> context_pool(num_threads);
const auto calc = [&](const int thread_num, const int64_t i) {
  if (!context_pool[thread_num]) context_pool[thread_num] = context.Clone();
  ...
};
StaticParallelForIndexLoop(DegreeOfParallelism(num_threads), 0, num_evals, calc, ParallelForBackend::BEST_AVAILABLE);
```

### [google-deepmind/mujoco](../../analyses/google-deepmind__mujoco.md)

- 근거: [doc/programming/simulation.rst · Multi-threading (siMultithread)](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/doc/programming/simulation.rst), [sample/testspeed.cc · 스레드별 mjData, 스레드별 통계](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/sample/testspeed.cc)
- 학습에 쓰는 법: CPU 벡터 환경은 코어 수만큼 워커, 워커당 시뮬 상태 1개 재사용, 모델은 공유.
- 함정: 작업 항목마다 스레드를 만들지 말 것
- 함정: mj_copyData 보다 상태만 복사 후 계산이 빠를 수 있음(문서)

```
Each thread only writes to its own mjData. Therefore no further synchronization among threads is needed.
... we create as many threads as there are processors, and then within the worker function we distribute the
work explicitly among threads. This approach is more efficient because the thread-specific mjData is large compared to the processor cache.
```

### [stack-of-tasks/pinocchio](../../analyses/stack-of-tasks__pinocchio.md)

- 근거: [include/pinocchio/src/algorithm/parallel/aba.hxx · abaInParallel](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/algorithm/parallel/aba.hxx), [include/pinocchio/multibody/pool.hpp · ModelPoolTpl](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/multibody/pool.hpp)
- 학습에 쓰는 법: CPU 병렬 환경 배치(q·v·tau를 열로 묶은 행렬)에서 스레드 로컬 작업공간을 미리 만들어 두면 공유 상태 경합 없이 배치 스텝을 돈다
- 함정: num_threads가 풀 크기보다 크면 오류(체크 있음)
- 함정: 작업량이 개체마다 다르면 static 스케줄이 불균형을 만든다

```
#pragma omp parallel for schedule(static) // same computational cost for all threads
for (i = 0; i < batch_size; i++) {
  const int thread_id = omp_get_thread_num();
  Data & data = datas[(size_t)thread_id];
  res.col(i) = aba(model, data, q.col(i), v.col(i), tau.col(i), Convention::WORLD); }
```

