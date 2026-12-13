# e271828e/Flight.jl analysis

- Repository: https://github.com/e271828e/Flight.jl (MIT, 17 stars), commit read `67109d6f`
- Relevance: core. It is a single-aircraft real-time simulation, but the **zero-allocation step** design and the way it is enforced by tests apply directly to speeding up training environments.

## Overview
It has three layers: FlightCore (causal modeling and simulation engine), FlightPhysics (attitude, geodesy, kinematics, piston, propeller, gear, control), and FlightApps (C172 fly-by-wire, 2D robot). The simulation stacks step/periodic/user/save as DiscreteCallbacks on a DifferentialEquations.jl integrator.

## Speed claims
| Claim | Source | Figure |
|---|---|---|
| "designed from the ground up to be allocation-free, enabling smooth and extremely fast simulation runs" | README.md | No numbers (zero allocation is guaranteed by tests) |

## Techniques
1. **Zero-allocation test gate** (`allocation-budget-test`)
   ```julia
   @test @ballocated(f_ode!($world)) == 0
   @test @ballocated(f_step!($world)) == 0
   @test @ballocated(f_periodic!(Unconditional(), $world)) == 0
   ```
   Applied to kinematics, landing gear and the entire C172 world, and re-checked after the control mode is changed.
2. **Hierarchical state views** (`hierarchical-state-views`): a child Model receives views (y/u/ẋ/x/s) of the parent ComponentArray. It connects to the integrator with a single `mdl.x .= u` / `u̇ .= mdl.ẋ` broadcast copy.
3. **isbits immutable outputs** (`isbits-immutable-outputs`): the constructor warns if it is not isbits. Output structs consist only of SVector fields (`PIVectorY`).
4. **@generated getproperty** (`compile-time-branching`): access to submodels, parameters and Δt is turned into a getfield chain at compile time.
5. **Multiple rates** (`multirate-subsampled-update`): specified with `Subsampled(md, K)`, and periodic runs only when the shared counter `_n % _N == 0` matches.
6. **RK4 fixed step** (`fixed-step-integration`): default dt 0.02 s, adaptive=false.
7. **StaticArrays** (`static-small-matrices`): used for small controllers and rotation operations.
8. **Gain-scheduling tables** (`table-interp-search`): offline LQR/PID design results are saved in HDF5 and looked up with Interpolations using linear BSpline + Flat extrapolation.
9. **Global→local derivative-free optimization** (`global-then-local-optimization`): PID tuning uses DIRECT-L then BOBYQA, and trim uses BOBYQA.

Use in training: put an allocation check like `@ballocated == 0` on environment step/reset in CI. Run physics at a fast dt and the policy at a K-times slower rate. Use the offline LQR table as an expert policy and baseline.

## Verification and measurement
- Allocated bytes are measured with BenchmarkTools `@ballocated`.
- The FiniteDiff linearized model is compared with the nonlinear response.

## Anti-patterns
- Real-time pacing is implemented as a busy wait (admitted in a code comment).
- From DiffEqCallbacks 4.15, PeriodicCallback became tied to a task-local cache and broke when stepped from another task, so it was changed to DiscreteCallback. A case where a library's internal state collided with thread and task boundaries.

## Sources
- https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightCore/src/modeling.jl
- https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightCore/src/sim.jl
- https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightPhysics/src/control.jl
- https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightPhysics/test/test_kinematics.jl
- https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightApps/test/c172/test_c172x1.jl
- https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightApps/design/pidopt.jl
