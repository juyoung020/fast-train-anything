# 완화 고정점 반복(0.03) 미수렴 시 완화계수 절반으로 재시도 (`relaxed-fixed-point-retry`)

- 분류: `convergence-control`
- 병목: `correctness-risk`, `iteration-count`
- 사용 저장소: 1개

## 사례

### [OpenSourceAWE/VortexStepMethod.jl](../../analyses/OpenSourceAWE__VortexStepMethod.jl.md)

- 근거: [src/solver.jl · solve_base! (relaxation_factor/2 재시도), SolverSettings(max_iterations=1500, rtol=1e-5, relaxation_factor=0.03)](https://github.com/OpenSourceAWE/VortexStepMethod.jl/blob/07c49672b5aac6a45081fd52daae239080a23df3/src/solver.jl)
- 학습에 쓰는 법: 환경 내부 비선형 풀이(트림·평형)가 가끔 발산하면 고정 횟수 안에서 보수적 재시도로 에피소드 중단을 줄인다.
- 함정: 실패 시 반복 수가 최대 두 배

