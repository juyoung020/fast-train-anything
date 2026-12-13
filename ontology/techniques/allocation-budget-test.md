# Enforce zero heap allocations during simulator AdvanceTo in tests with a LimitMalloc guard (`allocation-budget-test`)

- Category: `verification`
- Bottleneck: `correctness-risk`, `memory-bandwidth`, `memory-roundtrip`, `tail-latency`
- Repositories: 4

Also known as: Assert zero heap allocation of hot-loop step, chunk walk and event walk directly in the test suite / Enforce 0 heap allocations during simulator AdvanceTo as a test with a LimitMalloc guard / Enforce zero allocation of step functions via tests / Pin the hot-function allocation upper bound with unit tests (@benchmark allocs <= N)

## Cases

### [OpenSourceAWE/VortexStepMethod.jl](../../analyses/OpenSourceAWE__VortexStepMethod.jl.md)

- Evidence: [test/bench.jl · "Function Allocation Tests" (gamma_loop! allocs ≤ 10, calculate_AIC_matrices! ≤ 30, solve_base! ≤ 55, solve! ≤ 110)](https://github.com/OpenSourceAWE/VortexStepMethod.jl/blob/07c49672b5aac6a45081fd52daae239080a23df3/test/bench.jl)
- Use in training: Pinning an environment step's allocation count as an upper bound in CI catches GC-spike regressions immediately (tracemalloc for Python, recompile count for JAX).
- Pitfalls: Looks only at allocation count and does not gate time

```
result = @benchmark gamma_loop!(...) samples=1 evals=1
@test result.allocs ≤ 10
result = @benchmark solve_base!($solver, $body_aero, nothing) samples=1 evals=1
@test result.allocs <= 55
```

### [RobotLocomotion/drake](../../analyses/RobotLocomotion__drake.md)

- Evidence: [systems/analysis/test/simulator_limit_malloc_test.cc · NoHeapAllocsInSimulatorForSystemsWithoutContinuousState (test::LimitMalloc heap_alloc_checker({.max_num_allocations = 0}))](https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/systems/analysis/test/simulator_limit_malloc_test.cc), [common/test_utilities/limit_malloc.h · LimitMalloc / max_num_allocations](https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/common/test_utilities/limit_malloc.h)
- Use in training: Put a zero-allocation guard on the training loop's env.step path as a CI test to prevent regressions.
- Pitfalls: Comment - allocation timing is sensitive to implementation details, e.g. declaring an init event actually reduces the allocation count (#14543)

### [e271828e/Flight.jl](../../analyses/e271828e__Flight.jl.md)

- Evidence: [lib/FlightPhysics/test/test_kinematics.jl · @ballocated f_ode!](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightPhysics/test/test_kinematics.jl), [lib/FlightApps/test/c172/test_c172x1.jl · test_c172x1](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightApps/test/c172/test_c172x1.jl), [lib/FlightPhysics/test/test_landing_gear.jl · @ballocated f_step!](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightPhysics/test/test_landing_gear.jl)
- Use in training: Pinning zero heap allocation of env step/reset in unit tests keeps GC-jitter-free fixed throughput without regressions
- Pitfalls: Each control mode takes a different code path, so check per mode (tests re-check after mode switches)

```
@test @ballocated(f_ode!($world)) == 0
@test @ballocated(f_step!($world)) == 0
@test @ballocated(f_periodic!(Unconditional(), $world)) == 0
#test for allocations in the controller's current state
alloc && @test @ballocated(f_periodic!(Unconditional(), $world)) == 0
```

### [e271828e/Redstone.jl](../../analyses/e271828e__Redstone.jl.md)

- Evidence: [test/test_executor.jl · test_executor](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/test/test_executor.jl)
- Use in training: During simulator refactors, block in CI any regression where type instability or hidden boxing slows rollouts.
- Pitfalls: Measuring without a warmup call mixes in compile allocations, so always measure after a prior call

```
@test allocated_bytes(_projects!, events, xbuf, cursor) == 0
@test allocated_bytes(_guards!, events, store, xbuf, cursor) == 0
@test allocated_bytes(_fire!, events, store, xbuf, cursor) == 0
```

