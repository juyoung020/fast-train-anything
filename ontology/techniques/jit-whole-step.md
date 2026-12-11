# 스텝 전체 jit (`jit-whole-step`)

- 분류: `jit-compilation`
- 병목: `host-sync`, `launch-overhead`, `memory-roundtrip`, `pcie-transfer`, `python-overhead`, `recompilation`
- 사용 저장소: 18개

다른 이름: Anakin — 환경이 JAX 면 롤아웃·업데이트 전체를 pmap+scan / SCP 반복 전체를 lax.while_loop 안에 넣어 한 번 jit / make_train 이 돌려주는 train(rng) 전체(환경 포함)를 jax.jit 한 번으로 / mjx.step 을 jax.jit 으로 / mx.compile 로 그래프 병합·원소별 융합 + 컴파일 결과 캐시 / 고정 스텝 RK4 롤아웃 전체를 lax.scan + jit, 스케일된 파라미터 벡터만 추적 인자 / 다단계 리턴·V-trace 오차를 lax.scan(reverse) 로 계산, 배치는 vmap / 래퍼 step/reset을 jax.jit(static_argnums=0) / 롤아웃(generate_unroll)·미니배치 SGD·에폭을 중첩 lax.scan 으로 묶어 training_epoch 하나를 pmap / 롤아웃(행동 선택·env.step·지표·보상) 전체를 lax.scan 한 번으로 jit / 생성 전체를 jit 된 lax.while_loop 한 번으로(스텝마다 파이썬 왕복 없음), 스트림 모드만 스텝 jit / 스텝 전체 jit / 옵티마이저 한 스텝(손실·기울기·업데이트)을 eqx.filter_jit / 정책 포함 에피소드 롤아웃을 lax.scan 으로, 다시 MC 반복·개체군 축 vmap / 평가 주기(eval_freq)마다 eval_callback 을 부르는 학습 전체를 scan 으로 / 학습/환경 스텝 전체를 jit 하나로 / 함수 전체를 기호 추적해 C++ 계산 그래프로 실행

## 사례

### [EdanToledo/Stoix](../../analyses/EdanToledo__Stoix.md)

- 근거: [stoix/configs/arch/anakin.yaml · anakin 아키텍처 설정](https://github.com/EdanToledo/Stoix/blob/8fff19c94a478c1e1ff75fbf10396d488aa25d70/stoix/configs/arch/anakin.yaml)
- 학습에 쓰는 법: 환경을 JAX 로 옮길 수 있으면 Sebulba 대신 Anakin

### [OpenSCvx/OpenSCvx](../../analyses/OpenSCvx__OpenSCvx.md)

- 근거: [docs/UnderTheHood/batching_jit_grad.md · Problem.solve_jax](https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/docs/UnderTheHood/batching_jit_grad.md), [openscvx/algorithms/scvx/penalized_trust_region.py · PenalizedTrustRegion.step / converged](https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/openscvx/algorithms/scvx/penalized_trust_region.py)
- 학습에 쓰는 법: MPC 내부 루프·시나리오 스윕을 jit 1회 후 재사용
- 함정: while_loop 경로는 per-iteration 기록·실시간 출력·벽시계 time_limit 없음(solve() 와 분리)
- 함정: jax.grad 경로는 문서 스스로 best-effort, untested. while_loop 는 역방향 미분 불가(추정 - 고정 길이 scan 필요)

```
fast_solve = jax.jit(problem.solve_jax)
```

### [PineTreeLabs/archimedes](../../analyses/PineTreeLabs__archimedes.md)

- 근거: [src/archimedes/_core/_function/_compile.py · FunctionCache._compile](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/_core/_function/_compile.py), [docs/source/under-the-hood.md · Static arguments and caching 절](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/docs/source/under-the-hood.md)
- 학습에 쓰는 법: 환경 스텝·보상·관측을 하나의 compile 로 묶어 파이썬 왕복을 줄인다
- 함정: 작은 함수는 NumPy↔CasADi 변환 오버헤드 때문에 이득이 없을 수 있음(문서 명시)
- 함정: 순수 함수만 가능, 비정적 인자에 대한 파이썬 if 는 예측 불가 결과

```
# under-the-hood.md
# There is some overhead involved in transferring data back and forth between NumPy and CasADi,
# so for very small functions you may not see much performance improvement ...
# beneficial to embed as much of your program as possible into a single `compile`
```

### [RobertTLange/gymnax](../../analyses/RobertTLange__gymnax.md)

- 근거: [gymnax/experimental/rollout.py · RolloutWrapper.single_rollout (lax.scan), batch_rollout, population_rollout (vmap)](https://github.com/RobertTLange/gymnax/blob/031fcdc2d4eec0601318973014e7660b3ad739de/gymnax/experimental/rollout.py)
- 학습에 쓰는 법: ES·진화 전략 적합도 평가를 개체군×반복×스텝 한 번의 jit 호출로

```
pop_rollout = jax.vmap(self.batch_rollout, in_axes=(None, 0))
batch_rollout = jax.vmap(self.single_rollout, in_axes=(0, None))
```

### [alphabench/aeroid](../../analyses/alphabench__aeroid.md)

- 근거: [src/aeroid/autodiff.py · _JaxRollout.__init__](https://github.com/alphabench/aeroid/blob/3c876ee2068a672536b16abb009cce8c2c55052f/src/aeroid/autodiff.py)
- 학습에 쓰는 법: 파라미터 식별·도메인 랜덤화 보정에서 시뮬 롤아웃을 파라미터 하나만 추적하는 jit 함수로 만들어 최적화기·샘플러 스텝마다 재사용한다.
- 함정: (격자, x0, 출력) 조합마다 인스턴스를 새로 만들므로 그 조합이 바뀌면 재컴파일
- 함정: jax_enable_x64 를 켜지 않으면 jax.numpy 동역학이 numpy 경로에서 조용히 float32 로 계산된다(모듈 docstring 경고)

```
_, trajectory = jax.lax.scan(interval, x0_j, (times_j, controls_j, dt_j))
...
self._states = jax.jit(states_fn)
self._outputs = jax.jit(outputs_fn)
self._jacobian = jax.jit(jax.jacfwd(outputs_fn))
```

### [arriemeijer-creator/AeroJAX](../../analyses/arriemeijer-creator__AeroJAX.md)

- 근거: [solver/pure_functions/step.py · step_pure](https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/solver/pure_functions/step.py)
- 학습에 쓰는 법: 환경 스텝을 상태→상태 순수 함수로 만들어 통째로 jit.
- 함정: verbose=True면 jit 안 print가 추적 시점에만 찍힘

```
@jax.jit(static_argnames=['flow_type', 'advection_scheme', 'pressure_solver', 'les_model',
         'limiter', 'use_les', 'v_cycles', 'fast_mode', 'grid_type', 'verbose'])
def step_pure(state: SimState, mask, sdf, dx, dy, nu, U_inf, ...) -> SimState:
```

### [dynamicslab/hydrogym](../../analyses/dynamicslab__hydrogym.md)

- 근거: [hydrogym/jax/env_core.py · LogWrapper.step](https://github.com/dynamicslab/hydrogym/blob/11cf5773b7c39cdf866bc8caf385a0612337ec07/hydrogym/jax/env_core.py)
- 학습에 쓰는 법: 환경 스텝 전체 jit

### [google-deepmind/gemma](../../analyses/google-deepmind__gemma.md)

- 근거: [gemma/gm/text/_sampler_loop.py · _sample_loop: jax.lax.while_loop(cond_fn, step_fn, state)](https://github.com/google-deepmind/gemma/blob/19e2a13999ba10b818ee128dfe33a8d50afa1684/gemma/gm/text/_sampler_loop.py)
- 학습에 쓰는 법: LLM 롤아웃 생성을 장치 루프로

### [google-deepmind/rlax](../../analyses/google-deepmind__rlax.md)

- 근거: [rlax/_src/vtrace.py · vtrace: jax.lax.scan](https://github.com/google-deepmind/rlax/blob/036c859d6be16659db1dce7e4381431149a8eed3/rlax/_src/vtrace.py), [rlax/_src/multistep.py · lambda_returns](https://github.com/google-deepmind/rlax/blob/036c859d6be16659db1dce7e4381431149a8eed3/rlax/_src/multistep.py)
- 학습에 쓰는 법: GAE/V-trace 를 학습 스텝 jit 안에

### [google/brax](../../analyses/google__brax.md)

- 근거: [brax/training/agents/ppo/train.py · training_epoch (lax.scan(training_step, length=num_training_steps_per_epoch)), jax.pmap(training_epoch, donate_argnums=(0,1))](https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/training/agents/ppo/train.py), [brax/training/acting.py · generate_unroll (lax.scan, jax.jit(f, donate_argnums=(0,)))](https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/training/acting.py)
- 학습에 쓰는 법: 에폭 1회 = 장치 호출 1회. 호스트는 평가·로그 때만 개입
- 함정: 파이썬 쪽 시간 측정은 metrics block_until_ready 뒤에만 의미 있음

```
(training_state, state, _), loss_metrics = jax.lax.scan(
    training_step, (training_state, state, key), (), length=num_training_steps_per_epoch)
training_epoch = jax.pmap(training_epoch, axis_name=_PMAP_AXIS_NAME, donate_argnums=(0, 1))
```

### [jax-ml/jax](../../analyses/jax-ml__jax.md)

- 근거: [jax/_src/pjit.py · _cpp_pjit](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/jax/_src/pjit.py)
- 학습에 쓰는 법: 롤아웃·손실·업데이트를 한 jit 함수로 묶어 XLA 가 융합하게 한다.
- 함정: 작은 jit 여러 개로 쪼개면 디스패치 오버헤드와 융합 손실

### [keraJLi/rejax](../../analyses/keraJLi__rejax.md)

- 근거: [src/rejax/algos/algorithm.py · Algorithm.train (eval_freq, eval_callback)](https://github.com/keraJLi/rejax/blob/d7510951b7a89ca8463cb2a6d18e21750ec454ff/src/rejax/algos/algorithm.py)
- 학습에 쓰는 법: 평가도 jit 안 콜백으로 — 학습/평가 사이 호스트 전환 제거

```
eval_callback: Callable = struct.field(pytree_node=False)
```

### [learnsyslab/crazyflow](../../analyses/learnsyslab__crazyflow.md)

- 근거: [crazyflow/sim/sim.py · Sim.build_step_fn (jax.jit, static_argnames="n_steps")](https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/crazyflow/sim/sim.py)
- 학습에 쓰는 법: env.step 전체를 하나의 XLA 프로그램으로.
- 함정: n_steps 가 static 이라 값이 바뀌면 재컴파일

### [luchris429/purejaxrl](../../analyses/luchris429__purejaxrl.md)

- 근거: [purejaxrl/ppo.py · make_train, train_jit = jax.jit(make_train(config))](https://github.com/luchris429/purejaxrl/blob/31756b197773a52db763fdbe6d635e4b46522a73/purejaxrl/ppo.py)
- 효과: claim: 벡터화 없이 CleanRL 대비 10배; source: README.md; conditions: 단일 학습
- 학습에 쓰는 법: 학습 전체 = 장치 호출 1회 — CPU-GPU 왕복·파이썬 오버헤드 0
- 함정: 하이퍼파라미터가 파이썬 상수로 박혀 바꾸면 재컴파일

```
runner_state, traj_batch = jax.lax.scan(_env_step, runner_state, None, config["NUM_STEPS"])
_, advantages = jax.lax.scan(_get_advantages, ..., reverse=True, unroll=16)
runner_state, metric = jax.lax.scan(_update_step, runner_state, None, config["NUM_UPDATES"])
```

### [ml-explore/mlx](../../analyses/ml-explore__mlx.md)

- 근거: [docs/src/usage/compile.rst · Basics of Compile](https://github.com/ml-explore/mlx/blob/245dac1470d9179e0de202fb14455556cbe539b4/docs/src/usage/compile.rst), [mlx/compile.cpp · compile](https://github.com/ml-explore/mlx/blob/245dac1470d9179e0de202fb14455556cbe539b4/mlx/compile.cpp)
- 학습에 쓰는 법: 정책 업데이트 스텝 전체를 compile 해 원소별 연산을 한 Metal 커널로
- 함정: 입력 형상·dtype·차원 수가 바뀌면 재컴파일(문서) — shapeless 옵션 주의

```
Function compilation results in smaller graphs by merging common work
and fusing certain operations. ... MLX will cache compiled functions
```

### [sandialabs/pancax](../../analyses/sandialabs__pancax.md)

- 근거: [pancax/optimizers.py · AbstractOptimizer.__init__ (self.single_step = eqx.filter_jit(self._single_step))](https://github.com/sandialabs/pancax/blob/177ad09eb23c84f166f8621e855e5dee20ee510b/pancax/optimizers.py)
- 학습에 쓰는 법: 학습 스텝 전체를 한 jit 으로.
- 함정: 에폭 루프는 파이썬 for(Trainer.train) — 스텝마다 디스패치 1회

### [tayalmanan28/MuJoCo-Tutorial](../../analyses/tayalmanan28__MuJoCo-Tutorial.md)

- 근거: [examples/mjx_parallel.py · jit_step = jax.jit(mjx.step)](https://github.com/tayalmanan28/MuJoCo-Tutorial/blob/7cb080d2e68194576275880c825a4cea79b426e7/examples/mjx_parallel.py)
- 학습에 쓰는 법: 물리 스텝 전체를 jit 으로 묶어 파이썬 디스패치 제거
- 함정: 첫 호출은 컴파일 — 노트북 07 은 첫 호출을 측정 밖으로 뺌

### [waymo-research/waymax](../../analyses/waymo-research__waymax.md)

- 근거: [waymax/env/rollout.py · rollout (jax.lax.scan(_step, init_carry, xs=jnp.arange(rollout_num_steps)))](https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/env/rollout.py)
- 학습에 쓰는 법: 평가 롤아웃을 파이썬 루프 없이 장치에서 끝까지
- 함정: 스텝마다 지표·보상을 모두 계산해 출력에 쌓음 → 필요 없으면 메모리·연산 낭비

```
carry, output = jax.lax.scan(_step, init_carry, xs=jnp.arange(rollout_num_steps))
```

