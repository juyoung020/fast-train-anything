# Fixed dt removes branches and tail latency (`fixed-step-integration`)

- Category: `divergence`
- Bottleneck: `branch-divergence`, `iteration-count`, `memory-capacity`, `python-overhead`, `tail-latency`, `wallclock-eval-cost`
- Repositories: 7

Also known as: Allocation-free RK4 + supersampling (inner steps) + zero-order input hold / Default EulerSolver (nsteps sub-steps), dispatched to a loop-free dedicated path if nsteps==1 / Fixed-dt multistep integration (velocity AB2, position AB3, rotation Euler/Buss/local linearization) / Fixed-dt semi-implicit Euler integration with damping, mass and max-speed clamp, via entity vmap / Fixed-step RK4 for the training environment, adaptive dopri5 for data / Fixed-step RK4/Euler integrator with fixed inputs / RK4 fixed step by default

## Cases

### [JSBSim-Team/jsbsim](../../analyses/JSBSim-Team__jsbsim.md)

- Evidence: [src/models/FGPropagate.cpp · FGPropagate::Integrate / integrator_translational_rate = eAdamsBashforth2](https://github.com/JSBSim-Team/jsbsim/blob/7a99f438711842fc86231ab6e3be37e184359b73/src/models/FGPropagate.cpp)
- Use in training: Multistep AB is one derivative evaluation per step — 1/4 the RHS cost of RK4, but the history buffer joins per-instance state
- Pitfalls: multistep methods carry derivative history (5 slots like dqPQRidot) as state, and the history must be reset on reset

```
case eAdamsBashforth2: Integrand += dt*(1.5*ValDot[0] - 0.5*ValDot[1]);
case eAdamsBashforth3: Integrand += (1/12.0)*dt*(23.0*ValDot[0] - 16.0*ValDot[1] + 5.0*ValDot[2]);
```

### [JuliaControl/ModelPredictiveControl.jl](../../analyses/JuliaControl__ModelPredictiveControl.jl.md)

- Evidence: [src/model/solver.jl · solver_f! (RungeKutta{4})](https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/src/model/solver.jl)
- Use in training: Integrate the prediction model through views of a preallocated k̄ buffer to remove per-call allocations.
- Pitfalls: whole thing is allocation-free only if f! and h! don't allocate (docstring)

```
Ts_inner = Ts/supersample
isFOH_u = isdifferent(u, unext)
k1 = @views k̄[(1nx + 1):(2nx)]
```

### [TensorAeroSpace/TensorAeroSpace](../../analyses/TensorAeroSpace__TensorAeroSpace.md)

- Evidence: [tensoraerospace/aerospacemodel/b747/nonlinear/_integrators.py · rk4](https://github.com/TensorAeroSpace/TensorAeroSpace/blob/c4def9bda8035ec6996ed1a92bf63e14f0f4954e/tensoraerospace/aerospacemodel/b747/nonlinear/_integrators.py)
- Use in training: Fix the environment step length to get batching and determinism.

### [bold-lab-ai/JaxMARL](../../analyses/bold-lab-ai__JaxMARL.md)

- Evidence: [jaxmarl/environments/mpe/simple.py · SimpleMPE._integrate_state](https://github.com/bold-lab-ai/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/mpe/simple.py)
- Use in training: For simple point-mass physics, fixed dt + select clamp keeps all envs on the same instruction stream
- Pitfalls: over_max computes 0/0 at speed=0 — computed even if not selected

```
p_pos += p_vel * self.dt
p_vel = p_vel * (1 - self.damping)
p_vel += (p_force / mass) * self.dt * moveable
p_vel = jax.lax.select((speed > max_speed) & (max_speed >= 0), over_max, p_vel)
```

### [e271828e/Flight.jl](../../analyses/e271828e__Flight.jl.md)

- Evidence: [lib/FlightCore/src/sim.jl · Simulation (algorithm = RK4(), adaptive = false, dt = 0.02)](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightCore/src/sim.jl)
- Use in training: Fixed dt makes step time predictable, same cost for real-time and batch sim
- Pitfalls: Stiff phases like landing-gear contact are sensitive to dt choice (estimate)

```
algorithm::OrdinaryDiffEqAlgorithm = RK4(),
adaptive::Bool = false,
dt::Real = 0.02, #continuous dynamics integration step size
Δt::Real = dt, #periodic update interval
```

### [spencerfolk/rotorpy](../../analyses/spencerfolk__rotorpy.md)

- Evidence: [rotorpy/learning/quadrotor_environments.py · QuadrotorEnv.__init__ (integrator="rk4")](https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/rotorpy/learning/quadrotor_environments.py), [examples/benchmark_batched_simulation.py · main (# 'rk4' for fixed step size (faster))](https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/examples/benchmark_batched_simulation.py)
- Use in training: In RL environments, keep per-step cost constant with fixed-dt RK4 instead of an adaptive integrator
- Pitfalls: BatchedMultirotor defaults to dopri5 (adaptive) - the whole batch follows the step size of the stiffest drone (inferred)

```
self.quadrotors = BatchedMultirotor(..., integrator="rk4")
```

### [upb-lea/gym-electric-motor](../../analyses/upb-lea__gym-electric-motor.md)

- Evidence: [src/gym_electric_motor/physical_systems/solvers.py · EulerSolver.__init__ / _integrate_one_step ("For faster computation")](https://github.com/upb-lea/gym-electric-motor/blob/b474daf9cf1ef55e9161009cb06bb996072d0df0/src/gym_electric_motor/physical_systems/solvers.py)
- Use in training: Fix the path as a function pointer at creation time so it is called without a branch every step
- Pitfalls: A switching converter (finite) calls integrate cut at every switching instant - the number of integrations per step is variable

```
self._integrate = self._integrate_one_step if nsteps == 1 else self._integrate_nsteps
```

