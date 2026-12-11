# 워커의 env 를 k 개 split 으로 나눠 한 split 이 추론을 기다리는 동안 다른 split 시뮬 (`double-buffered-sampling`)

- 분류: `async-pipelining`
- 병목: `host-sync`, `tail-latency`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: env 를 buffers 개 묶음으로 나눠 묶음별 pthread 가 정책 forward→D2H→OpenMP env step→H2D 를 번갈아 수행 / 워커의 env 를 k 개 split 으로 나눠 한 split 이 추론을 기다리는 동안 다른 split 시뮬

## 사례

### [PufferAI/PufferLib](../../analyses/PufferAI__PufferLib.md)

- 근거: [src/pufferl.cu · vec_thread_main, env_start (pthread_create per buffer), "#pragma omp parallel for schedule(static)"](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/pufferl.cu)
- 학습에 쓰는 법: CPU 환경에서 GPU 추론 지연과 env 스텝을 겹친다
- 함정: 구간별 cudaEvent·clock_gettime 로 model/copy/env 시간을 따로 누적

```
#pragma omp parallel for schedule(static) num_threads(vec->num_workers)
for (int i = env_start; i < env_start + env_count; i++) puf_step(&envs[i]);
```

### [alex-petrenko/sample-factory](../../analyses/alex-petrenko__sample-factory.md)

- 근거: [sample_factory/algo/sampling/rollout_worker.py · RolloutWorker.__init__ (num_splits = cfg.worker_num_splits), advance_rollouts(split_idx)](https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/sampling/rollout_worker.py), [sample_factory/algo/utils/shared_buffers.py · alloc_policy_output_tensors (envs_per_split)](https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/utils/shared_buffers.py)
- 학습에 쓰는 법: CPU 시뮬 + GPU 정책이면 env 를 두 묶음으로 나눠 GPU 추론 지연을 시뮬 시간 뒤에 숨긴다
- 함정: vector_size 가 num_splits 로 나누어 떨어져야 함

```
self.num_splits = cfg.worker_num_splits
assert self.vector_size % self.num_splits == 0, "Vector size should be divisible by num_splits"
```

