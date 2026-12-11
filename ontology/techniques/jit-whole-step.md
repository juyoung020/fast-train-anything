# 함수 전체를 기호 추적해 C++ 계산 그래프로 실행 (`jit-whole-step`)

- 분류: `jit-compilation`
- 병목: `host-sync`, `launch-overhead`, `python-overhead`, `recompilation`
- 사용 저장소: 7개

다른 이름: SCP 반복 전체를 lax.while_loop 안에 넣어 한 번 jit / mjx.step 을 jax.jit 으로 / 고정 스텝 RK4 롤아웃 전체를 lax.scan + jit, 스케일된 파라미터 벡터만 추적 인자 / 래퍼 step/reset을 jax.jit(static_argnums=0) / 스텝 전체 jit / 학습/환경 스텝 전체를 jit 하나로 / 함수 전체를 기호 추적해 C++ 계산 그래프로 실행

## 사례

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

### [jax-ml/jax](../../analyses/jax-ml__jax.md)

- 근거: [jax/_src/pjit.py · _cpp_pjit](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/jax/_src/pjit.py)
- 학습에 쓰는 법: 롤아웃·손실·업데이트를 한 jit 함수로 묶어 XLA 가 융합하게 한다.
- 함정: 작은 jit 여러 개로 쪼개면 디스패치 오버헤드와 융합 손실

### [tayalmanan28/MuJoCo-Tutorial](../../analyses/tayalmanan28__MuJoCo-Tutorial.md)

- 근거: [examples/mjx_parallel.py · jit_step = jax.jit(mjx.step)](https://github.com/tayalmanan28/MuJoCo-Tutorial/blob/7cb080d2e68194576275880c825a4cea79b426e7/examples/mjx_parallel.py)
- 학습에 쓰는 법: 물리 스텝 전체를 jit 으로 묶어 파이썬 디스패치 제거
- 함정: 첫 호출은 컴파일 — 노트북 07 은 첫 호출을 측정 밖으로 뺌

