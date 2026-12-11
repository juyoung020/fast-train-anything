# SubprocVecEnv 는 대부분 이득 없고 메모리만 먹는다며 DummyVecEnv 기본, 선택 가능 (`vecenv-choice-dummy-default`)

- 분류: `env-vectorization`
- 병목: `communication`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [DLR-RM/rl-baselines3-zoo](../../analyses/DLR-RM__rl-baselines3-zoo.md)

- 근거: [rl_zoo3/exp_manager.py · create_envs (make_vec_env vec_env_cls)](https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/rl_zoo3/exp_manager.py)
- 학습에 쓰는 법: 가벼운 환경은 단일 프로세스 벡터화(IPC 비용 없음), 무거운 환경만 프로세스 병렬.
- 함정: 환경 스텝이 무거운(물리·렌더) 경우만 Subproc 이 이득 — 측정 후 선택

```
# On most env, SubprocVecEnv does not help and is quite memory hungry,
# therefore, we use DummyVecEnv by default
```

