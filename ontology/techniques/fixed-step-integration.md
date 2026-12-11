# 할당 없는 RK4 + 슈퍼샘플링(내부 스텝) + 입력 1차 홀드 (`fixed-step-integration`)

- 분류: `divergence`
- 병목: `iteration-count`, `memory-capacity`, `python-overhead`, `tail-latency`
- 사용 저장소: 5개

다른 이름: RK4 고정 스텝 기본 / 기본 EulerSolver(nsteps 하위 스텝), nsteps==1 이면 루프 없는 전용 경로로 디스패치 / 입력 고정 RK4/Euler 고정 스텝 적분기 / 학습 환경은 고정 스텝 RK4, 데이터용은 적응형 dopri5 / 할당 없는 RK4 + 슈퍼샘플링(내부 스텝) + 입력 1차 홀드

## 사례

### [JuliaControl/ModelPredictiveControl.jl](../../analyses/JuliaControl__ModelPredictiveControl.jl.md)

- 근거: [src/model/solver.jl · solver_f! (RungeKutta{4})](https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/src/model/solver.jl)
- 학습에 쓰는 법: 예측 모델 적분을 미리 잡은 k̄ 버퍼의 view 로 해 매 호출 할당을 없앤다.
- 함정: f!·h! 가 할당하지 않아야 전체가 할당 0(docstring)

```
Ts_inner = Ts/supersample
isFOH_u = isdifferent(u, unext)
k1 = @views k̄[(1nx + 1):(2nx)]
```

### [TensorAeroSpace/TensorAeroSpace](../../analyses/TensorAeroSpace__TensorAeroSpace.md)

- 근거: [tensoraerospace/aerospacemodel/b747/nonlinear/_integrators.py · rk4](https://github.com/TensorAeroSpace/TensorAeroSpace/blob/c4def9bda8035ec6996ed1a92bf63e14f0f4954e/tensoraerospace/aerospacemodel/b747/nonlinear/_integrators.py)
- 학습에 쓰는 법: 환경 스텝 길이를 고정해 배치화·결정성을 확보한다.

### [e271828e/Flight.jl](../../analyses/e271828e__Flight.jl.md)

- 근거: [lib/FlightCore/src/sim.jl · Simulation (algorithm = RK4(), adaptive = false, dt = 0.02)](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightCore/src/sim.jl)
- 학습에 쓰는 법: 고정 dt 로 스텝 시간을 예측 가능하게 해 실시간·배치 시뮬 모두 동일 비용
- 함정: 착륙 기어 접촉 같은 강성 구간은 dt 선택에 민감(추정)

```
algorithm::OrdinaryDiffEqAlgorithm = RK4(),
adaptive::Bool = false,
dt::Real = 0.02, #continuous dynamics integration step size
Δt::Real = dt, #periodic update interval
```

### [spencerfolk/rotorpy](../../analyses/spencerfolk__rotorpy.md)

- 근거: [rotorpy/learning/quadrotor_environments.py · QuadrotorEnv.__init__ (integrator="rk4")](https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/rotorpy/learning/quadrotor_environments.py), [examples/benchmark_batched_simulation.py · main (# 'rk4' for fixed step size (faster))](https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/examples/benchmark_batched_simulation.py)
- 학습에 쓰는 법: RL 환경에서는 적응형 적분기 대신 고정 dt RK4로 스텝 비용을 일정하게
- 함정: BatchedMultirotor 기본값은 dopri5(적응형) — 배치 전체가 가장 뻣뻣한 드론의 스텝 크기를 따라감(추정)

```
self.quadrotors = BatchedMultirotor(..., integrator="rk4")
```

### [upb-lea/gym-electric-motor](../../analyses/upb-lea__gym-electric-motor.md)

- 근거: [src/gym_electric_motor/physical_systems/solvers.py · EulerSolver.__init__ / _integrate_one_step ("For faster computation")](https://github.com/upb-lea/gym-electric-motor/blob/b474daf9cf1ef55e9161009cb06bb996072d0df0/src/gym_electric_motor/physical_systems/solvers.py)
- 학습에 쓰는 법: 생성 시점에 경로를 함수 포인터로 고정해 스텝마다 분기 없이 호출
- 함정: 스위칭 컨버터(finite)는 스위칭 시점마다 integrate 를 끊어 호출 — 스텝당 적분 횟수가 가변

```
self._integrate = self._integrate_one_step if nsteps == 1 else self._integrate_nsteps
```

