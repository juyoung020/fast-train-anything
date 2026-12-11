# 제어 한 스텝의 물리 하위 스텝 n 회를 mj_step(model, data, nstep) 한 번의 C 호출로 (`substeps-in-kernel`)

- 분류: `kernel-structure`
- 병목: `launch-overhead`, `memory-roundtrip`, `python-overhead`
- 사용 저장소: 9개

다른 이름: RK4 시간 루프를 lax.scan/fori_loop 안에 넣어 jit 한 번 / mj_step(nstep=n_substeps) 로 하위 스텝을 C 루프 안에서 / 물리 하위 스텝을 고리 안에 펼쳐(substeps회 clear→액추에이터→step) 같은 그래프에 포함 / 상태를 레지스터에 올린 채 커널 안에서 n_sub 프레임 반복, 끝에 한 번 쓰기 / 액션 1회의 하위 시뮬 스텝을 lax.scan 안에 / 여러 스텝을 lax.scan 안에 / 제어 1스텝당 PyBullet 여러 스텝(PYB_STEPS_PER_CTRL) 반복 / 제어 주기당 PYB_STEPS_PER_CTRL 물리 스텝(파이썬 루프) / 제어 한 스텝의 물리 하위 스텝 n 회를 mj_step(model, data, nstep) 한 번의 C 호출로

## 사례

### [Farama-Foundation/Gymnasium-Robotics](../../analyses/Farama-Foundation__Gymnasium-Robotics.md)

- 근거: [gymnasium_robotics/envs/robot_env.py · MujocoRobotEnv._mujoco_step — mj_step(self.model, self.data, nstep=self.n_substeps)](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/600a0b425b5a8df64927c88feb9f8b36d9bfeeb6/gymnasium_robotics/envs/robot_env.py)
- 학습에 쓰는 법: 제어 1회당 물리 n 회를 파이썬 루프 대신 엔진 내부 반복으로

### [ImperialCollegeLondon/FENIAX](../../analyses/ImperialCollegeLondon__FENIAX.md)

- 근거: [feniax/systems/sollibs/runge_kutta.py · rk4 (@partial(jax.jit, static_argnames=['N','f']), jax.lax.scan)](https://github.com/ImperialCollegeLondon/FENIAX/blob/710b94981eb4e0101a35a6953b5c243219f16be4/feniax/systems/sollibs/runge_kutta.py), [feniax/systems/sollibs/runge_kutta.py · rk4fori](https://github.com/ImperialCollegeLondon/FENIAX/blob/710b94981eb4e0101a35a6953b5c243219f16be4/feniax/systems/sollibs/runge_kutta.py)
- 학습에 쓰는 법: 고정 dt 적분 루프를 scan 으로 넣어 스텝마다 파이썬 왕복이 없게 한다.
- 함정: N·f 가 static 이라 스텝 수가 바뀌면 재컴파일

```
@partial(jax.jit, static_argnames=['N', 'f'])
def rk4(ys0, dt, N, f, args):
    ...
    last_carry, yt = jax.lax.scan(step, (0, ys0), None, length = N - 1)
```

### [breuerpeter/nexus](../../analyses/breuerpeter__nexus.md)

- 근거: [nexus_uav/_src/core/stages.py · build_ring (for _ in range(substeps))](https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/nexus_uav/_src/core/stages.py)
- 학습에 쓰는 법: 제어 주기 > 물리 주기일 때 하위 스텝을 그래프 하나에 넣어 정책 1회 호출당 호스트 왕복을 1번으로
- 함정: 하위 스텝 동안 제어 입력은 zero-order-hold

### [dynamicslab/hydrogym](../../analyses/dynamicslab__hydrogym.md)

- 근거: [hydrogym/jax/envs/channel_fd.py · jax.lax.scan(body, st0, None, length=self.nsteps)](https://github.com/dynamicslab/hydrogym/blob/11cf5773b7c39cdf866bc8caf385a0612337ec07/hydrogym/jax/envs/channel_fd.py), [hydrogym/jax/solvers/channel_fd.py · ChannelFD.run](https://github.com/dynamicslab/hydrogym/blob/11cf5773b7c39cdf866bc8caf385a0612337ec07/hydrogym/jax/solvers/channel_fd.py)
- 학습에 쓰는 법: 제어 주기 사이의 유체 스텝을 scan으로 묶어 jit 한 번에

### [google-deepmind/dm_control](../../analyses/google-deepmind__dm_control.md)

- 근거: [dm_control/mujoco/engine.py · Physics.step / _step_with_up_to_date_position_velocity](https://github.com/google-deepmind/dm_control/blob/21a9dec6f27944d357ac10dd67188de049e6ac70/dm_control/mujoco/engine.py), [dm_control/rl/control.py · Environment.step (self._physics.step(self._n_sub_steps))](https://github.com/google-deepmind/dm_control/blob/21a9dec6f27944d357ac10dd67188de049e6ac70/dm_control/rl/control.py)
- 학습에 쓰는 법: 하위 스텝 사이에 파이썬 개입이 없으면 C 루프에 nstep 을 넘겨 경계 횡단을 1회로
- 함정: legacy_step=True 는 관측 동기화를 위해 mj_step1 을 추가 호출(Euler 가정, RK4 면 추가 mj_step1 필요 주석)
- 함정: Composer 는 하위 스텝마다 파이썬 훅(before_substep/after_substep)을 부르므로 이 이득이 사라짐

```
mujoco.mj_step2(self.model.ptr, self.data.ptr)
if nstep > 1:
    mujoco.mj_step(self.model.ptr, self.data.ptr, nstep-1)
mujoco.mj_step1(self.model.ptr, self.data.ptr)
```

### [juyoung020/jsbsim-f16-cuda](../../analyses/juyoung020__jsbsim-f16-cuda.md)

- 근거: [jsbsim_f16_cuda/fused_core.py · stick_step (#pragma unroll 1 / for k < n_sub / core_store)](https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/jsbsim_f16_cuda/fused_core.py)
- 효과: claim: torch+CUDA graph 대비 87–227배; source: docs/benchmarks.md; conditions: RTX 5070 Ti, fp32, 1,024–262,144기
- 학습에 쓰는 법: 제어 주기 1회에 물리 여러 프레임이면 하위 스텝을 커널 안 루프로 돌려 상태 왕복을 없앤다.
- 함정: CUDA graph 는 런치만 없애고 중간값 전역메모리 왕복은 못 없앤다 — 단일 융합 커널에는 graph 효과 거의 없음

```
#pragma unroll 1
for (int k = 0; k < n_sub; ++k) {
    Pre s; core_pre(c, s, E);
    core_post(c, s, E, h0, h1, h2, h3, snap, dbg ? ... : 0);
}
core_store(c, P, i, N);
```

### [learnsyslab/gym-pybullet-drones](../../analyses/learnsyslab__gym-pybullet-drones.md)

- 근거: [gym_pybullet_drones/envs/BaseAviary.py · BaseAviary.step](https://github.com/learnsyslab/gym-pybullet-drones/blob/ec356345fbd9fa43b5495b457dd0f5dd13bcdccb/gym_pybullet_drones/envs/BaseAviary.py)
- 학습에 쓰는 법: 제어/물리 주기 분리 구조는 따르되, 개체 루프는 배치 연산 또는 GPU 커널로 바꿔야 한다.
- 함정: PYB_FREQ 가 CTRL_FREQ 의 배수여야 함(생성자에서 검사)
- 함정: 드론 수 x 하위스텝 x 물리 모드 분기가 전부 파이썬 - 드론 80대에서 실시간 미만

```
for _ in range(self.PYB_STEPS_PER_CTRL):
    for i in range (self.NUM_DRONES):
        if self.PHYSICS == Physics.PYB:
            self._physics(clipped_action[i, :], i)
    ...
    if self.PHYSICS != Physics.DYN:
        p.stepSimulation(physicsClientId=self.CLIENT)
```

### [learnsyslab/safe-control-gym](../../analyses/learnsyslab__safe-control-gym.md)

- 근거: [safe_control_gym/envs/gym_pybullet_drones/base_aviary.py · BaseAviary._advance_simulation](https://github.com/learnsyslab/safe-control-gym/blob/6b5391d014f36fdfa0f9d22d92c77387e5274308/safe_control_gym/envs/gym_pybullet_drones/base_aviary.py)
- 학습에 쓰는 법: 제어 주기와 물리 주기를 분리하되, 고속화하려면 하위 스텝을 컴파일 코드 안으로 넣어야 한다.
- 함정: 하위 스텝 루프가 파이썬 + 매 스텝 분기라 GPU 커널 내 하위 스텝 융합과는 성격이 다름

```
for _ in range(self.PYB_STEPS_PER_CTRL):
    ...
    if self.PHYSICS != Physics.DYN:
        p.stepSimulation(physicsClientId=self.PYB_CLIENT)
```

### [tayalmanan28/MuJoCo-Tutorial](../../analyses/tayalmanan28__MuJoCo-Tutorial.md)

- 근거: [examples/mjx_parallel.py · simulate_batch (jax.lax.scan(step_fn, data, None, length=n_steps))](https://github.com/tayalmanan28/MuJoCo-Tutorial/blob/7cb080d2e68194576275880c825a4cea79b426e7/examples/mjx_parallel.py)
- 학습에 쓰는 법: 롤아웃 n 스텝을 scan 으로 컴파일해 호스트 왕복 제거
- 함정: 노트북 07 의 처리량 측정은 파이썬 for 루프로 batched_step 을 반복(스캔 미사용) — 스캔판보다 느림(추정)

