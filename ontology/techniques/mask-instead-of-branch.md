# 히스토리 버퍼 첫 푸시 채움을 boolean 인덱싱 대신 torch.where(out=) 로 장치에서 (`mask-instead-of-branch`)

- 분류: `divergence`
- 병목: `branch-divergence`, `host-sync`, `python-overhead`, `tail-latency`
- 사용 저장소: 9개

다른 이름: AutoResetWrapper 의 lax.cond 를 VmapWrapper 로 감싸면 배치 select 로 변환(양쪽 다 계산) / Metropolis 수락/거절을 마스크로 / env_idx 로 _reset_mask 를 세워 해당 env 만 재초기화(부분 리셋), 시드도 env 별 배치 RNG / reset(env_mask) 로 지정 env 만 초기화, 나머지는 지난 측정 유지 / step 마다 reset_env 를 함께 계산하고 done 으로 lax.select — 분기 없는 자동 리셋 / 마스크 리셋(jnp.where) + 제어 주기를 스텝 카운터 마스크로 / 비용 판정을 분기 대신 torch.where 마스크로 / 수렴한 스테이션은 np.where 로 값 고정, 전체 수렴 시 조기 종료 / 히스토리 버퍼 첫 푸시 채움을 boolean 인덱싱 대신 torch.where(out=) 로 장치에서

## 사례

### [PKU-Alignment/safety-gymnasium](../../analyses/PKU-Alignment__safety-gymnasium.md)

- 근거: [safety_gymnasium/tasks/safe_isaac_gym/envs/tasks/ShadowHandOver_Safe_joint.py · compute_cost](https://github.com/PKU-Alignment/safety-gymnasium/blob/ae966e511b9927f06b39c727ca5c650136a4e696/safety_gymnasium/tasks/safe_isaac_gym/envs/tasks/ShadowHandOver_Safe_joint.py)
- 학습에 쓰는 법: 배치 환경 조건부 신호는 where 로

### [RobertTLange/gymnax](../../analyses/RobertTLange__gymnax.md)

- 근거: [gymnax/environments/environment.py · Environment.step (obs_re, state_re = self.reset_env; jax.lax.select(done, x, y))](https://github.com/RobertTLange/gymnax/blob/031fcdc2d4eec0601318973014e7660b3ad739de/gymnax/environments/environment.py)
- 학습에 쓰는 법: vmap 된 env 에서 done 분기를 없애 모든 env 가 같은 명령 흐름으로 진행
- 함정: 리셋이 비싼 환경이면 매 스텝 리셋 계산이 낭비 — brax 식 첫 상태 캐시나 리셋 빈도 조절 고려
- 함정: 부트스트랩에는 info["final_observation"] 을 써야 함

```
obs_re, state_re = self.reset_env(key_reset, params)
state = jax.tree.map(lambda x, y: jax.lax.select(done, x, y), state_re, state_st)
info = {**info, "final_observation": obs_st}
```

### [Setuav/PyThrust](../../analyses/Setuav__PyThrust.md)

- 근거: [pythrust/propeller/bem.py · solve_stations (np.where(active, ...))](https://github.com/Setuav/PyThrust/blob/2cf072e0457d9824e4ba0797fa828ce1e2243ae0/pythrust/propeller/bem.py)
- 학습에 쓰는 법: 배치 반복 솔버는 원소별 분기 대신 마스크 갱신 + any() 조기 종료.

### [google-deepmind/mujoco_playground](../../analyses/google-deepmind__mujoco_playground.md)

- 근거: [third_party/reaf_sim/docs/user_guide/device_layer.rst · Reset (env_mask)](https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/third_party/reaf_sim/docs/user_guide/device_layer.rst)
- 학습에 쓰는 법: 부분 리셋을 마스크로

### [haosulab/ManiSkill](../../analyses/haosulab__ManiSkill.md)

- 근거: [mani_skill/envs/sapien_env.py · BaseEnv.reset (self.scene._reset_mask[env_idx] = True)](https://github.com/haosulab/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/envs/sapien_env.py), [mani_skill/envs/sapien_env.py · _set_episode_rng (BatchedRNG)](https://github.com/haosulab/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/envs/sapien_env.py)
- 학습에 쓰는 법: 끝난 env 만 리셋하고 나머지는 계속 진행
- 함정: numpy 기반 배치 RNG 는 GPU/CPU 시뮬 결과를 같게 하려는 것 — 대신 호스트 난수 생성 비용

### [instadeepai/jumanji](../../analyses/instadeepai__jumanji.md)

- 근거: [jumanji/wrappers.py · AutoResetWrapper.step (jax.lax.cond(timestep.last(), self._auto_reset, ...)), VmapWrapper](https://github.com/instadeepai/jumanji/blob/be60de60db789cb708224523ced5271294584a6a/jumanji/wrappers.py)
- 학습에 쓰는 법: 래퍼 순서를 Vmap(AutoReset(env)) 로 두고 리셋 비용을 측정해 두 경로 계산이 감당 가능한지 확인
- 함정: vmap 아래 cond 는 select 가 되어 리셋 경로가 매 스텝 전 env 에 대해 실행됨(JAX 의미론) — 리셋이 비싸면 비용
- 함정: 종료 관측은 extras["next_obs"] 에 저장(truncation 부트스트랩용)

```
state, timestep = jax.lax.cond(timestep.last(), self._auto_reset,
    lambda s, t: (s, self._maybe_add_obs_to_extras(t)), state, timestep)
```

### [isaac-sim/IsaacLab](../../analyses/isaac-sim__IsaacLab.md)

- 근거: [source/isaaclab/isaaclab/utils/buffers/circular_buffer.py · CircularBuffer.append ("branchless backfill")](https://github.com/isaac-sim/IsaacLab/blob/fc1f5ea4b6066913c85529761e748186f255189b/source/isaaclab/isaaclab/utils/buffers/circular_buffer.py)
- 학습에 쓰는 법: 관측 히스토리·지연 버퍼에서 any()/불리언 인덱싱을 쓰지 않는다

```
# branchless backfill: boolean-mask indexing and an any() gate both synchronize
# the stream; torch.where(out=...) stays on-device
torch.where(mask, data.unsqueeze(0), self._buffer, out=self._buffer)
```

### [learnsyslab/crazyflow](../../analyses/learnsyslab__crazyflow.md)

- 근거: [crazyflow/utils.py · pytree_replace / broadcast_mask](https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/crazyflow/utils.py), [crazyflow/sim/functional.py · controllable (steps, freq)](https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/crazyflow/sim/functional.py)
- 학습에 쓰는 법: 에피소드 종료 월드만 where 로 교체하고, 저주파 제어는 스텝 카운터 마스크로 같은 jit 안에서.

### [nasa/SMCPy](../../analyses/nasa__SMCPy.md)

- 근거: [smcpy/mcmc/vector_mcmc.py · VectorMCMC._perform_mcmc_step](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/mcmc/vector_mcmc.py)
- 학습에 쓰는 법: 개체별 분기(리셋·수락)를 where 로 바꿔 배치 전체를 같은 경로로 진행

