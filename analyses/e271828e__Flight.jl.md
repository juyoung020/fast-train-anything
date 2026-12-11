# e271828e/Flight.jl 분석

- 저장소: https://github.com/e271828e/Flight.jl (MIT, 17★), 읽은 커밋 `67109d6f`
- 관련도: core. 단일 기체 실시간 시뮬이지만 **할당 0 스텝** 설계와 그것을 테스트로 강제하는 방식이 학습 환경 고속화에 바로 쓰인다.

## 개요
FlightCore(인과 모델링·시뮬 엔진), FlightPhysics(자세·측지·운동학·피스톤·프로펠러·기어·제어), FlightApps(C172 플라이바이와이어, 2D 로봇) 세 층으로 되어 있다. 시뮬은 DifferentialEquations.jl integrator 위에 DiscreteCallback으로 step/periodic/user/save를 얹는다.

## 속도 주장
| 주장 | 출처 | 수치 |
|---|---|---|
| "designed from the ground up to be allocation-free, enabling smooth and extremely fast simulation runs" | README.md | 수치 없음(할당 0은 테스트로 보장) |

## 기법
1. **할당 0 테스트 게이트** (`zero-allocation-step-test`)
   ```julia
   @test @ballocated(f_ode!($world)) == 0
   @test @ballocated(f_step!($world)) == 0
   @test @ballocated(f_periodic!(Unconditional(), $world)) == 0
   ```
   kinematics, 착륙 기어, C172 world 전체에 걸고, 제어 모드를 바꾼 뒤에도 다시 검사한다.
2. **계층 상태 뷰** (`hierarchical-state-views`): 하위 Model은 부모 ComponentArray의 뷰(y/u/ẋ/x/s)를 받는다. integrator와는 `mdl.x .= u` / `u̇ .= mdl.ẋ` 브로드캐스트 복사 한 번으로 연결된다.
3. **isbits 불변 출력** (`isbits-immutable-outputs`): isbits가 아니면 생성자가 경고를 띄운다. 출력 구조체는 SVector 필드로만 구성한다(`PIVectorY`).
4. **@generated getproperty** (`compile-time-branching`): 하위 모델·파라미터·Δt 접근을 컴파일 시점에 getfield 체인으로 바꾼다.
5. **다중 주기** (`multirate-subsampled-update`): `Subsampled(md, K)` 로 지정하고, 공유 카운터 `_n % _N == 0` 일 때만 periodic을 실행한다.
6. **RK4 고정 스텝** (`fixed-step-integration`): 기본 dt 0.02 s, adaptive=false.
7. **StaticArrays** (`static-small-vectors`): 소형 제어기·회전 연산에 쓴다.
8. **이득 스케줄링 표** (`table-interp-search`): 오프라인 LQR/PID 설계 결과를 HDF5에 저장하고 Interpolations로 선형 BSpline + Flat 외삽 조회를 한다.
9. **전역→국소 무미분 최적화** (`global-then-local-optimization`): PID 튜닝은 DIRECT-L 다음 BOBYQA, 트림은 BOBYQA를 쓴다.

학습에 쓰는 법: 환경 step/reset에 `@ballocated == 0` 같은 할당 검사를 CI로 건다. 물리는 빠른 dt로, 정책은 K배 느린 주기로 돌린다. 오프라인 LQR 표는 전문가 정책·기준선으로 쓴다.

## 검증·측정
- BenchmarkTools `@ballocated` 로 할당 바이트를 잰다.
- FiniteDiff 선형화 모델과 비선형 응답을 비교한다.

## 반면교사
- 실시간 페이싱을 바쁜 대기로 구현했다(코드 주석에서도 인정).
- DiffEqCallbacks 4.15부터 PeriodicCallback이 task-local 캐시에 묶이면서, 다른 태스크에서 스텝하면 깨져 DiscreteCallback으로 바꿨다. 라이브러리 내부 상태가 스레드·태스크 경계와 충돌한 사례다.

## 출처
- https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightCore/src/modeling.jl
- https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightCore/src/sim.jl
- https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightPhysics/src/control.jl
- https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightPhysics/test/test_kinematics.jl
- https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightApps/test/c172/test_c172x1.jl
- https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightApps/design/pidopt.jl
