# 스텝 함수 할당 0 을 테스트로 강제 (`zero-allocation-step-test`)

- 분류: `verification`
- 병목: `memory-roundtrip`, `tail-latency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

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

