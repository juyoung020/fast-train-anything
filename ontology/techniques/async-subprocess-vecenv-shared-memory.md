# 하위 프로세스 벡터 환경, 관측은 공유 메모리에 직접 쓰고 파이프로는 스칼라(보상·비용·종료)만 (`async-subprocess-vecenv-shared-memory`)

- 분류: `env-vectorization`
- 병목: `python-overhead`, `serialization`, `wallclock-eval-cost`
- 사용 저장소: 3개 · 씨앗 목록에 없는 새 기법

다른 이름: ParallelEnv - 워커별 공유메모리 TensorDict 버퍼로 관측·행동 교환 / SubprocVecEnv 다중 프로세스 병렬 환경 / 하위 프로세스 벡터 환경, 관측은 공유 메모리에 직접 쓰고 파이프로는 스칼라(보상·비용·종료)만

## 사례

### [PKU-Alignment/safety-gymnasium](../../analyses/PKU-Alignment__safety-gymnasium.md)

- 근거: [safety_gymnasium/vector/async_vector_env.py · SafetyAsyncVectorEnv / _worker_shared_memory](https://github.com/PKU-Alignment/safety-gymnasium/blob/ae966e511b9927f06b39c727ca5c650136a4e696/safety_gymnasium/vector/async_vector_env.py)
- 학습에 쓰는 법: CPU 물리 환경 다수를 프로세스 병렬로 돌릴 때 관측 배열을 피클하지 않고 공유 메모리로 전달
- 함정: gymnasium AsyncVectorEnv 를 비용(cost) 반환용으로 복제·확장한 것 — 상위 버전 변경을 따라가야 함

```
write_to_shared_memory(observation_space, index, observation, shared_memory)
pipe.send(((None, reward, cost, terminated, truncated, info), True))
```

### [learnsyslab/safe-control-gym](../../analyses/learnsyslab__safe-control-gym.md)

- 근거: [safe_control_gym/envs/env_wrappers/vectorized_env/subproc_vec_env.py · SubprocVecEnv](https://github.com/learnsyslab/safe-control-gym/blob/6b5391d014f36fdfa0f9d22d92c77387e5274308/safe_control_gym/envs/env_wrappers/vectorized_env/subproc_vec_env.py)
- 학습에 쓰는 법: CPU 물리 환경은 코어 수만큼 프로세스로 나눠 처리량을 선형에 가깝게 늘린다.
- 함정: 파이프 직렬화 비용 - 관측이 크면 공유메모리 필요

### [pytorch/rl](../../analyses/pytorch__rl.md)

- 근거: [torchrl/envs/batched_envs.py · ParallelEnv / shared_tensordict_parent](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/envs/batched_envs.py)
- 학습에 쓰는 법: CPU 시뮬을 다중 프로세스로 돌릴 때 공유메모리 버퍼로 직렬화를 없앤다.
- 함정: use_buffers=False 면 pickle 경로(느림), consolidate 옵션으로 TensorDict 를 단일 버퍼로 묶어 전송
- 함정: pin_memory 는 배치 환경에서 폐기(ValueError)

```
view.shared_tensordicts = self._select_indices(self.shared_tensordicts, indices)
view.shared_tensordict_parent = LazyStackedTensorDict(*view.shared_tensordicts)
```

