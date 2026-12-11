# 자동 리셋 없는 변형(NoAutoReset)을 따로 제공해 트레이너가 리셋 풀·배치 리셋 전략을 선택 (`cached-first-state-autoreset`)

- 분류: `training-loop`
- 병목: `branch-divergence`, `wallclock-eval-cost`
- 사용 저장소: 2개

다른 이름: 리셋 때 새 초기화 대신 저장된 첫 상태·첫 관측으로 jnp.where 교체, 진짜 리셋은 평가 주기마다 num_resets_per_eval 회 / 자동 리셋 없는 변형(NoAutoReset)을 따로 제공해 트레이너가 리셋 풀·배치 리셋 전략을 선택

## 사례

### [MichaelTMatthews/Craftax](../../analyses/MichaelTMatthews__Craftax.md)

- 근거: [craftax/craftax/envs/craftax_symbolic_env.py · CraftaxSymbolicEnvNoAutoReset (name "Craftax-Symbolic-NoAutoReset-v1"), reset_env (generate_world)](https://github.com/MichaelTMatthews/Craftax/blob/d8499d3da008f21c8b67404aae72551c9b1d636a/craftax/craftax/envs/craftax_symbolic_env.py)
- 학습에 쓰는 법: 리셋이 비싼 환경은 자동 리셋을 env 밖으로 빼서 미리 생성한 초기 상태 풀에서 교체
- 함정: world_gen 이 무거워 매 스텝 select 자동 리셋(gymnax 방식)이면 전 env 가 매 스텝 월드 생성 비용을 냄(추정)

```
state = generate_world(_rng, params, self.static_env_params)
```

### [google/brax](../../analyses/google__brax.md)

- 근거: [brax/envs/wrappers/training.py · AutoResetWrapper.step (first_pipeline_state, first_obs, where_done)](https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/envs/wrappers/training.py), [brax/training/agents/ppo/train.py · num_resets_per_eval](https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/training/agents/ppo/train.py)
- 학습에 쓰는 법: 리셋 비용이 큰 시뮬에서 리셋을 where 한 번으로; 다양성은 주기적 재리셋·초기조건 풀로 보완
- 함정: 같은 env 는 매번 같은 초기 상태로 돌아가 초기조건 다양성이 줄어듦 — num_resets_per_eval 로 주기적 재샘플

```
pipeline_state = jax.tree.map(where_done, state.info['first_pipeline_state'], state.pipeline_state)
obs = jax.tree.map(where_done, state.info['first_obs'], state.obs)
```

