# 핫루프 스텝·청크 워크·이벤트 워크의 힙 할당량 0 바이트를 테스트 스위트에서 직접 단언 (`allocation-budget-test`)

- 분류: `verification`
- 병목: `correctness-risk`, `memory-bandwidth`, `memory-roundtrip`, `tail-latency`
- 사용 저장소: 4개

다른 이름: LimitMalloc 가드로 시뮬레이터 AdvanceTo 중 힙 할당 0회를 테스트로 강제 / 스텝 함수 할당 0 을 테스트로 강제 / 핫 함수 할당 수 상한을 단위 테스트로 고정(@benchmark allocs ≤ N) / 핫루프 스텝·청크 워크·이벤트 워크의 힙 할당량 0 바이트를 테스트 스위트에서 직접 단언

## 사례

### [OpenSourceAWE/VortexStepMethod.jl](../../analyses/OpenSourceAWE__VortexStepMethod.jl.md)

- 근거: [test/bench.jl · "Function Allocation Tests" (gamma_loop! allocs ≤ 10, calculate_AIC_matrices! ≤ 30, solve_base! ≤ 55, solve! ≤ 110)](https://github.com/OpenSourceAWE/VortexStepMethod.jl/blob/07c49672b5aac6a45081fd52daae239080a23df3/test/bench.jl)
- 학습에 쓰는 법: 환경 step 의 할당 수를 CI 에서 상한으로 고정하면 GC 튐 회귀를 바로 잡는다(Python 이면 tracemalloc, JAX 면 재컴파일 수).
- 함정: 할당 수만 보고 시간은 게이트하지 않음

```
result = @benchmark gamma_loop!(...) samples=1 evals=1
@test result.allocs ≤ 10
result = @benchmark solve_base!($solver, $body_aero, nothing) samples=1 evals=1
@test result.allocs <= 55
```

### [RobotLocomotion/drake](../../analyses/RobotLocomotion__drake.md)

- 근거: [systems/analysis/test/simulator_limit_malloc_test.cc · NoHeapAllocsInSimulatorForSystemsWithoutContinuousState (test::LimitMalloc heap_alloc_checker({.max_num_allocations = 0}))](https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/systems/analysis/test/simulator_limit_malloc_test.cc), [common/test_utilities/limit_malloc.h · LimitMalloc / max_num_allocations](https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/common/test_utilities/limit_malloc.h)
- 학습에 쓰는 법: 학습 루프의 env.step 경로에 할당 0 가드를 CI 테스트로 걸어 회귀를 막는다.
- 함정: 주석 - init 이벤트를 선언하면 오히려 할당 수가 줄어드는 등 할당 시점이 구현 세부에 민감(#14543)

### [e271828e/Flight.jl](../../analyses/e271828e__Flight.jl.md)

- 근거: [lib/FlightPhysics/test/test_kinematics.jl · @ballocated f_ode!](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightPhysics/test/test_kinematics.jl), [lib/FlightApps/test/c172/test_c172x1.jl · test_c172x1](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightApps/test/c172/test_c172x1.jl), [lib/FlightPhysics/test/test_landing_gear.jl · @ballocated f_step!](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightPhysics/test/test_landing_gear.jl)
- 학습에 쓰는 법: 환경 step/reset 의 힙 할당 0 을 단위 테스트로 고정하면 GC 지터 없는 고정 처리량을 회귀 없이 유지
- 함정: 제어 모드마다 다른 코드 경로라 모드별로 다시 검사해야 함(테스트가 모드 전환 후 반복 검사)

```
@test @ballocated(f_ode!($world)) == 0
@test @ballocated(f_step!($world)) == 0
@test @ballocated(f_periodic!(Unconditional(), $world)) == 0
#test for allocations in the controller's current state
alloc && @test @ballocated(f_periodic!(Unconditional(), $world)) == 0
```

### [e271828e/Redstone.jl](../../analyses/e271828e__Redstone.jl.md)

- 근거: [test/test_executor.jl · test_executor](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/test/test_executor.jl)
- 학습에 쓰는 법: 시뮬레이터 리팩터링 중 타입 불안정이나 숨은 박싱으로 롤아웃 속도가 떨어지는 회귀를 CI에서 즉시 차단한다.
- 함정: 워밍업 호출 없이 측정하면 컴파일 할당이 섞이므로 반드시 사전 호출 후 측정해야 함

```
@test allocated_bytes(_projects!, events, xbuf, cursor) == 0
@test allocated_bytes(_guards!, events, store, xbuf, cursor) == 0
@test allocated_bytes(_fire!, events, store, xbuf, cursor) == 0
```

