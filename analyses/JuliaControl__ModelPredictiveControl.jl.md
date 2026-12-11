# JuliaControl/ModelPredictiveControl.jl

## 개요
선형·비선형·DAE 모델용 MPC 와 이동구간추정(MHE) Julia 패키지. JuMP 로 QP(OSQP·DAQP)·NLP(Ipopt·MadNLP) 를 풀고, 전사(transcription)는 단일·다중 슈팅·사다리꼴·직교 콜로케이션. 매 주기 같은 구조 문제를 빠르게 다시 푸는 기법이 모여 있다. relevance: core.

## 속도 주장
없음(벤치는 CI 비교용).

## 기법
### 1. 시프트 웜스타트 (shifted-warm-start-mpc)
`src/controller/transcription.jl` `set_warmstart!`: ΔU 를 nu 만큼 당기고 끝은 0, 상태·대수·콜로케이션 블록도 한 칸씩, 마지막은 복제. 실패 시 웜스타트 해제.

### 2. 값·기울기 메모이제이션 (objective-memo-cache)
`nonlinmpc.jl` `update_objective!`/`update_con!`: `isdifferent(Z̃_arg, Z̃_J)` 일 때만 `value_and_gradient!`/`value_and_jacobian!`. JuMP 의 개별 콜백(값·기울기)이 롤아웃을 공유.

### 3. 희소 AD (jacobian-coloring) + prepare 캐시 (ad-preparation-reuse)
`AutoSparse(AutoForwardDiff; TracerSparsityDetector, GreedyColoringAlgorithm)`, `prepare_gradient/jacobian/hessian` + `Cache(...)` 작업 버퍼.

### 4. 할당 없는 RK4 슈퍼샘플 (fixed-step-integration)
`src/model/solver.jl`: 사전 k̄ 버퍼 view, 입력 1차 홀드(`isdifferent(u, unext)`).

### 5. 기타
- `precompile.jl` 작업부하 사전 컴파일(precompile-workload)
- `limit_solve_time(optim, Ts)` 솔버 시간 상한(limit-solve-time)

## 검증·측정
- 기능 테스트 + Aqua + doctest. 벤치는 `benchmark/` SUITE, `.github/workflows/benchmark.yml` 이 `benchmark` 라벨 PR 에 AirspeedVelocity 비교 코멘트.

## 반면교사
- 특기할 것 없음. 단, 공용 러너 벤치는 차단용이 아닌 참고용.

## 출처
- https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/src/controller/transcription.jl
- https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/src/controller/nonlinmpc.jl
- https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/src/general.jl
- https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/src/model/solver.jl
- https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/.github/workflows/benchmark.yml
