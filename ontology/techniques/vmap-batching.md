# 함수형 환경(FuncEnv)의 transition·reward·observation 을 jax.vmap 으로 벡터화 (`vmap-batching`)

- 분류: `vectorization`
- 병목: `iteration-count`, `low-occupancy`, `python-overhead`, `recompilation`
- 사용 저장소: 15개

다른 이름: Gymnax 래퍼에서 reset/step을 vmap / JAX 솔버는 다중 입력을 GPU 에선 vmap, CPU 에선 asyncio 태스크로 병렬, 컴파일된 solve 를 모델별 캐시 / is_vectorized 모델은 여러 샘플을 열로 묶어 한 번에 next_state / vmap (내부는 scan 으로 직렬 구현) / vmap 으로 개체 축 배치 / 개체 축 배치 텐서로 다수 드론 동시 적분 / 결정 노드 축으로 동역학·야코비안 vmap, 문제 축으로 solve_jax vmap / 기체 축을 텐서 배치 차원으로 두고 PyTorch 연산으로 일괄 적분 / 기체·미사일 단위 vmap, 환경 단위 vmap / 받음각 스윕을 vmap 슬롯 + NamedSharding, 앞 점 해로 웜스타트, 끝난 슬롯 빼며 재컴파일 1회 / 요소 × 적분점 이중 vmap 으로 약형 적분·구성식 평가 / 입자 전체를 한 번의 모델 호출로 평가 / 초기 상태 배치를 vmap 으로 만들고 스텝도 vmap / 하중 케이스(밀도·속도·돌풍 길이·세기) 축을 vmap 으로 묶어 해석 전체를 배치 / 함수형 환경(FuncEnv)의 transition·reward·observation 을 jax.vmap 으로 벡터화

## 사례

### [Farama-Foundation/Gymnasium](../../analyses/Farama-Foundation__Gymnasium.md)

- 근거: [gymnasium/envs/functional_jax_env.py · FunctionalJaxVectorEnv.__init__ (self.func_env.transform(jax.vmap))](https://github.com/Farama-Foundation/Gymnasium/blob/87e6a07ddda432501f58c50c830cd0c6bb68f19b/gymnasium/envs/functional_jax_env.py), [gymnasium/envs/phys2d/cartpole.py · CartPoleFunctional](https://github.com/Farama-Foundation/Gymnasium/blob/87e6a07ddda432501f58c50c830cd0c6bb68f19b/gymnasium/envs/phys2d/cartpole.py)
- 학습에 쓰는 법: 순수 함수형 상태 전이로 쓰면 vmap·jit·scan 으로 롤아웃 전체를 컴파일할 수 있다.
- 함정: 스텝 자체는 파이썬에서 함수 호출 - 학습 루프 전체 jit 가 아니면 호스트 왕복 남음

### [ImperialCollegeLondon/FENIAX](../../analyses/ImperialCollegeLondon__FENIAX.md)

- 근거: [feniax/intrinsic/dynamicShard.py · main_20g21_3 (main_vmap = jax.vmap(_main_20g21_3))](https://github.com/ImperialCollegeLondon/FENIAX/blob/710b94981eb4e0101a35a6953b5c243219f16be4/feniax/intrinsic/dynamicShard.py)
- 효과: claim: 512 돌풍 케이스 38 초(A100); source: README.md; conditions: FP64
- 학습에 쓰는 법: 환경 파라미터(밀도·풍속 등)만 다른 수백 개 시뮬을 vmap 으로 한 번에 돌려 도메인 랜덤화 롤아웃을 만든다.
- 함정: 적응 스텝 ODE 를 vmap 하면 배치 전체가 가장 느린 케이스 스텝 수를 따름(추정)

```
def _main_20g21_3(inp):
    rho_inf, u_inf, gust_length, gust_intensity = inp[0], inp[1], inp[2], inp[3]
    ...
    sol = eqsolver(dq_dynamic.dq_20g21, dq_args, config.system.solver_settings, q0=q0, ...)
main_vmap = jax.vmap(_main_20g21_3)
results = main_vmap(inputs)
```

### [OpenSCvx/OpenSCvx](../../analyses/OpenSCvx__OpenSCvx.md)

- 근거: [openscvx/discretization/linearize_discretize.py · LinearizeDiscretize.get_solver](https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/openscvx/discretization/linearize_discretize.py), [docs/UnderTheHood/batching_jit_grad.md · jax.vmap(problem.solve_jax)](https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/docs/UnderTheHood/batching_jit_grad.md)
- 학습에 쓰는 법: 궤적 최적화 기반 전문가 시연·초기조건 다수를 한 번의 batched 호출로 생성(모방학습 데이터, 커리큘럼)

```
A_fn = jax.jacfwd(dynamics.f, argnums=0)
f_vmapped = jax.vmap(dynamics.f, in_axes=(0, 0, 0, None))
A_vmapped = jax.vmap(A_fn, in_axes=(0, 0, 0, None))
```

### [PineTreeLabs/archimedes](../../analyses/PineTreeLabs__archimedes.md)

- 근거: [src/archimedes/_core/_function/_control_flow.py · vmap](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/_core/_function/_control_flow.py)
- 학습에 쓰는 법: API 편의용. 대량 병렬 환경에는 JAX/GPU 백엔드가 따로 필요
- 함정: vmap 이 병렬 SIMD/스레드가 아니라 scan(fold) 위의 직렬 반복 — 배치 처리량 이득을 기대하면 안 됨

```
# when the arrays are "raveled" we can scan over inputs/outputs efficiently
# Split the arguments into fixed (in_axes = None) and mapped (in_axes != None)
# This way we don't have to scan over the fixed data, only the mapped args
```

### [dynamicslab/hydrogym](../../analyses/dynamicslab__hydrogym.md)

- 근거: [hydrogym/jax/env_core.py · self.step = jax.vmap(self._env.step, in_axes=(0, 0, 0, None))](https://github.com/dynamicslab/hydrogym/blob/11cf5773b7c39cdf866bc8caf385a0612337ec07/hydrogym/jax/env_core.py)
- 학습에 쓰는 법: JAX 유체 환경 다수를 한 배치로

### [giovannicatalani/jax-rans](../../analyses/giovannicatalani__jax-rans.md)

- 근거: [src/jaxrans/sweep.py · sweep (warm_start)](https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/src/jaxrans/sweep.py)
- 학습에 쓰는 법: 여러 조건의 시뮬을 한 실행 파일에 배치하고, 수렴한 개체는 배치에서 빼는 per-entity-early-exit 변형.
- 함정: 끝난 슬롯도 계산 비용을 계속 먹음 → 배치를 줄이며 재컴파일(1회).

### [jax-ml/jax](../../analyses/jax-ml__jax.md)

- 근거: [jax/_src/api.py · vmap](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/jax/_src/api.py)
- 학습에 쓰는 법: 단일 환경 스텝 함수를 vmap 해 수천 환경을 한 번에.

### [nasa/SMCPy](../../analyses/nasa__SMCPy.md)

- 근거: [smcpy/mcmc/vector_mcmc.py · VectorMCMC._perform_mcmc_step](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/mcmc/vector_mcmc.py), [README.md · model(params) — params[:, [0]] * x + params[:, [1]]](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/README.md)
- 학습에 쓰는 법: 정책·보상 파라미터 후보를 개체 축으로 묶어 시뮬 한 번에 평가하고 수락/거절은 np.where 마스크로 처리
- 함정: 사용자 모델이 (입자 수, 파라미터) 배열을 받아 (입자 수, 출력) 배열을 내야 함 — 루프형 모델이면 이득 없음

```
new_inputs = self.proposal(inputs, cov)
new_log_priors = self.evaluate_log_priors(new_inputs)
new_log_like = self._eval_log_like_if_prior_nonzero(new_log_priors, new_inputs)
...
inputs = np.where(rejected, inputs, new_inputs)
```

### [nasa/progpy](../../analyses/nasa__progpy.md)

- 근거: [src/progpy/prognostics_model.py · is_vectorized](https://github.com/nasa/progpy/blob/69d625fff76f554f83b43f4f3cc55d6b59eb0f0f/src/progpy/prognostics_model.py), [src/progpy/predictors/monte_carlo.py · # Non-vectorized prediction (샘플마다 while 루프)](https://github.com/nasa/progpy/blob/69d625fff76f554f83b43f4f3cc55d6b59eb0f0f/src/progpy/predictors/monte_carlo.py)
- 학습에 쓰는 법: MC 롤아웃은 샘플 축 벡터화 모델로.
- 함정: MonteCarlo 예측기 기본 경로는 샘플별 파이썬 루프(비벡터화) — 대량 샘플에서 병목(추정).

### [pybamm-team/PyBaMM](../../analyses/pybamm-team__PyBaMM.md)

- 근거: [packages/pybamm/src/pybamm/solvers/jax_solver.py · JaxSolver._integrate (_cached_solves, platform 분기)](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm/src/pybamm/solvers/jax_solver.py)
- 학습에 쓰는 법: 배치 전략을 장치 종류로 고름(CPU 스레드 / GPU vmap)
- 함정: 장치마다 최적 배치 방식이 다르다는 것을 코드가 분기로 인정

```
elif platform.startswith("cpu"):
    # cpu execution runs faster when multithreaded
elif platform.startswith(("gpu", "tpu", "metal")):
    # gpu execution runs faster when parallelised with vmap
```

### [sandialabs/pancax](../../analyses/sandialabs__pancax.md)

- 근거: [pancax/physics_kernels/base.py · element_pp.constitutive_method (vmap(vmap(func, ...), ...))](https://github.com/sandialabs/pancax/blob/177ad09eb23c84f166f8621e855e5dee20ee510b/pancax/physics_kernels/base.py)
- 학습에 쓰는 법: 격자·입자 단위 물리량을 vmap 두 겹으로 표현해 루프 없이.

### [spencerfolk/rotorpy](../../analyses/spencerfolk__rotorpy.md)

- 근거: [rotorpy/vehicles/multirotor.py · BatchedMultirotor._s_dot_fn](https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/rotorpy/vehicles/multirotor.py), [rotorpy/vehicles/multirotor.py · BatchedMultirotorParams](https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/rotorpy/vehicles/multirotor.py)
- 효과: claim: CPU에서 >1000대일 때 순차 대비 25배; source: README.md; conditions: 모든 드론 같은 궤적, dopri5
- 학습에 쓰는 법: 학습 환경을 드론 1대 루프 대신 (N,·) 텐서 연산으로 구성해 VecEnv 전체를 한 번의 텐서 호출로 진행
- 함정: vmap 이 아니라 손으로 배치 축을 단 별도 클래스라 순차판과 코드가 이중화됨(동치 테스트로 보완)
- 함정: 드론별 파라미터를 리스트 컴프리헨션으로 텐서화(초기화 비용, 일회성)

```
R = roma.unitquat_to_rotmat(state['q'][idxs]).double()
rotor_accel = (1 / self.params.tau_m[idxs]) * (cmd_rotor_speeds - rotor_speeds)
M_force = -torch.einsum('bijk, bik->bj', self.params.rotor_geometry_hat_maps[idxs], T + H)
```

### [tayalmanan28/MuJoCo-Tutorial](../../analyses/tayalmanan28__MuJoCo-Tutorial.md)

- 근거: [examples/mjx_parallel.py · jax.vmap(lambda vel: mjx_data.replace(qvel=vel))](https://github.com/tayalmanan28/MuJoCo-Tutorial/blob/7cb080d2e68194576275880c825a4cea79b426e7/examples/mjx_parallel.py), [tutorial/07_mjx.ipynb · batched_step = jax.vmap(mjx.step, in_axes=(None, 0))](https://github.com/tayalmanan28/MuJoCo-Tutorial/blob/7cb080d2e68194576275880c825a4cea79b426e7/tutorial/07_mjx.ipynb)
- 학습에 쓰는 법: 환경 수천 개를 모델 공유(in_axes=None) + 데이터 배치로 한 번에 스텝
- 함정: 노트북은 "Ideal batch size 1024–8192" 를 권장(근거 측정 없음)

### [xuecy22/AeroPlanax](../../analyses/xuecy22__AeroPlanax.md)

- 근거: [envs/aeroplanax.py · step_sim_fn (jax.vmap(fighterplane.update, in_axes=(0,0,None)), jax.vmap(missile.update))](https://github.com/xuecy22/AeroPlanax/blob/40fe2dd8768a133e5adec9648f91b79617950970/envs/aeroplanax.py), [train_heading.py · _env_step (jax.vmap(env.step))](https://github.com/xuecy22/AeroPlanax/blob/40fe2dd8768a133e5adec9648f91b79617950970/train_heading.py)
- 학습에 쓰는 법: 에이전트 축과 환경 축 이중 vmap 으로 다중 에이전트 배치.

### [xuecy22/NeuralPlane](../../analyses/xuecy22__NeuralPlane.md)

- 근거: [envs/models/F16_model.py · F16Model.update](https://github.com/xuecy22/NeuralPlane/blob/29e67605c5338d5170a3a927c47d18c125a02590/envs/models/F16_model.py), [envs/models/F16/F16_dynamics.py · F16Dynamics.forward / nlplant](https://github.com/xuecy22/NeuralPlane/blob/29e67605c5338d5170a3a927c47d18c125a02590/envs/models/F16/F16_dynamics.py)
- 학습에 쓰는 법: 첫 단계 GPU 병렬화의 기본형(텐서 배치). 다음 단계는 jit/메가커널.
- 함정: eager 실행이라 연산마다 커널 런치 — 커널 융합·CUDA graph 없음

```
self.s = odeint(self.dynamics, torch.hstack((self.s, self.u)),
                torch.tensor([0., self.dt], device=self.device),
                method=self.solver)[1, :, :self.num_states]
```

