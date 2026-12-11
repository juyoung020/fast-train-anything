# SciML/OrdinaryDiffEq.jl 분석

## 개요
Julia ODE/DAE 솔버 모노레포(lib/ 아래 60여 하위 패키지). 커밋 `fff26e8`. 속도는 "솔버를 덜 일하게"(알고리즘 선택·재사용·제어)에서 나온다.

## 속도 주장
저장소 안 정량 수치 없음(SciMLBenchmarks 별도, 추정).

## 기법
1. **강성 자동 전환** `lib/OrdinaryDiffEqDefault/src/default_alg.jl::is_stiff/default_autoswitch`. `eigen_est*dt/안정영역크기`로 강성 판정, 연속 판정 횟수로 전환. 크기·허용오차로 솔버 표 선택(>500 KrylovFBDF, >50 FBDF, 작은 계 Rodas5P/Rosenbrock23, 비강성 Tsit5/Vern7). NaN 추정은 강성으로.
2. **Jacobian·W 재사용** `OrdinaryDiffEqDifferentiation/src/derivative_utils.jl::do_newJW`. γdt 변화율이 cutoff 이하이고 Newton 수렴이 괜찮으면 재분해 생략. Rosenbrock은 `jac_reuse_gamma_tol=0.03`·`max_jac_age`. 선형 계는 Hessenberg 재이동 O(n²).
3. **PI/PID 컨트롤러** `OrdinaryDiffEqCore/src/integrators/controllers.jl`.
4. **SIMD 단계 짝짓기** `OrdinaryDiffEqSIMDRK/src/perform_step.jl`: 독립 단계 2개를 `Vec`로 묶고 RHS를 SIMD 원소형으로 호출.
5. **FSAL**, **@muladd/@.. 융합 브로드캐스트** (Tsit5).
6. **PR 벤치 게이트** `.github/workflows/benchmark.yml` (AirspeedVelocity, ubuntu-latest).

## 학습에 쓰는 법
접촉·고강성 구간만 음해로 가는 적응 시뮬, Jacobian 재사용으로 음해 스텝 비용 절감, 컨트롤러로 거부 스텝 축소.

## 반면교사
- 공용 러너 벤치는 잡음 큼. NaN 강성 추정 버그 이력.

## 출처
- https://github.com/SciML/OrdinaryDiffEq.jl/blob/fff26e8ae9f8e659f7bd40fe3898d585eac84afb/lib/OrdinaryDiffEqDefault/src/default_alg.jl
- https://github.com/SciML/OrdinaryDiffEq.jl/blob/fff26e8ae9f8e659f7bd40fe3898d585eac84afb/lib/OrdinaryDiffEqDifferentiation/src/derivative_utils.jl
- https://github.com/SciML/OrdinaryDiffEq.jl/blob/fff26e8ae9f8e659f7bd40fe3898d585eac84afb/lib/OrdinaryDiffEqSIMDRK/src/perform_step.jl
- https://github.com/SciML/OrdinaryDiffEq.jl/blob/fff26e8ae9f8e659f7bd40fe3898d585eac84afb/lib/OrdinaryDiffEqCore/src/integrators/controllers.jl
- https://github.com/SciML/OrdinaryDiffEq.jl/blob/fff26e8ae9f8e659f7bd40fe3898d585eac84afb/.github/workflows/benchmark.yml
