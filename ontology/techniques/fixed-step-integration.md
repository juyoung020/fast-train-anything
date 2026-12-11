# 할당 없는 RK4 + 슈퍼샘플링(내부 스텝) + 입력 1차 홀드 (`fixed-step-integration`)

- 분류: `divergence`
- 병목: `branch-divergence`, `iteration-count`, `memory-capacity`, `python-overhead`, `tail-latency`, `wallclock-eval-cost`
- 사용 저장소: 7개

다른 이름: RK4 고정 스텝 기본 / 감쇠·질량·최대속도 클램프를 포함한 고정 dt 반암시 오일러 적분을 개체 vmap 으로 / 고정 dt 다단계 적분(속도 AB2, 위치 AB3, 회전 Euler/Buss/국소 선형화) / 기본 EulerSolver(nsteps 하위 스텝), nsteps==1 이면 루프 없는 전용 경로로 디스패치 / 입력 고정 RK4/Euler 고정 스텝 적분기 / 학습 환경은 고정 스텝 RK4, 데이터용은 적응형 dopri5 / 할당 없는 RK4 + 슈퍼샘플링(내부 스텝) + 입력 1차 홀드

## 사례

### [JSBSim-Team/jsbsim](../../analyses/JSBSim-Team__jsbsim.md)

- 근거: [src/models/FGPropagate.cpp · FGPropagate::Integrate / integrator_translational_rate = eAdamsBashforth2](https://github.com/JSBSim-Team/jsbsim/blob/7a99f438711842fc86231ab6e3be37e184359b73/src/models/FGPropagate.cpp)
- 학습에 쓰는 법: 다단계 AB 는 스텝당 미분 평가 1회 — RK4 대비 RHS 비용 1/4, 대신 이력 버퍼를 개체 상태에 포함
- 함정: 다단계법은 미분값 이력(dqPQRidot 등 5칸)을 상태로 들고 다녀야 하고 리셋 시 이력도 초기화해야 함

```
case eAdamsBashforth2: Integrand += dt*(1.5*ValDot[0] - 0.5*ValDot[1]);
case eAdamsBashforth3: Integrand += (1/12.0)*dt*(23.0*ValDot[0] - 16.0*ValDot[1] + 5.0*ValDot[2]);
```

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

### [bold-lab-ai/JaxMARL](../../analyses/bold-lab-ai__JaxMARL.md)

- 근거: [jaxmarl/environments/mpe/simple.py · SimpleMPE._integrate_state](https://github.com/bold-lab-ai/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/mpe/simple.py)
- 학습에 쓰는 법: 간단한 질점 물리는 고정 dt + select 클램프로 모든 env 가 같은 명령 흐름
- 함정: over_max 계산이 speed=0 에서 0/0 — 선택되지 않아도 계산됨

```
p_pos += p_vel * self.dt
p_vel = p_vel * (1 - self.damping)
p_vel += (p_force / mass) * self.dt * moveable
p_vel = jax.lax.select((speed > max_speed) & (max_speed >= 0), over_max, p_vel)
```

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

