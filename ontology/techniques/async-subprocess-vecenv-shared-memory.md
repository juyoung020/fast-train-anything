# 하위 프로세스 벡터 환경, 관측은 공유 메모리에 직접 쓰고 파이프로는 스칼라(보상·비용·종료)만 (`async-subprocess-vecenv-shared-memory`)

- 분류: `env-vectorization`
- 병목: `python-overhead`, `serialization`, `wallclock-eval-cost`
- 사용 저장소: 3개

다른 이름: AsyncVectorEnv - 워커가 관측을 공유메모리 버퍼에 직접 기록 / SubprocVecEnv 다중 프로세스 병렬 환경 / 하위 프로세스 벡터 환경, 관측은 공유 메모리에 직접 쓰고 파이프로는 스칼라(보상·비용·종료)만

## 사례

### [Farama-Foundation/Gymnasium](../../analyses/Farama-Foundation__Gymnasium.md)

- 근거: [gymnasium/vector/async_vector_env.py · AsyncVectorEnv.__init__](https://github.com/Farama-Foundation/Gymnasium/blob/87e6a07ddda432501f58c50c830cd0c6bb68f19b/gymnasium/vector/async_vector_env.py), [gymnasium/vector/utils/shared_memory.py · create_shared_memory / write_to_shared_memory](https://github.com/Farama-Foundation/Gymnasium/blob/87e6a07ddda432501f58c50c830cd0c6bb68f19b/gymnasium/vector/utils/shared_memory.py)
- 학습에 쓰는 법: CPU 환경 다중 프로세스에서 관측을 파이프 직렬화 대신 공유메모리로 받는다.
- 함정: copy=False 면 반환 관측이 다음 step 에서 덮어써짐
- 함정: 커스텀 공간은 공유메모리 미지원 - shared_memory=False(느림)로 폴백

```
if self.shared_memory:
    _obs_buffer = create_shared_memory(self.single_observation_space, n=self.num_envs, ctx=ctx)
    self.observations = read_from_shared_memory(self.single_observation_space, _obs_buffer, n=self.num_envs)
```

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

