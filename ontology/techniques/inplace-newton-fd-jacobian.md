# 제자리 FD 야코비안 + LAPACK getrf!/getrs! + 백트래킹 뉴턴 (`inplace-newton-fd-jacobian`)

- 분류: `gradient-based`
- 병목: `iteration-count`
- 사용 저장소: 1개

## 사례

### [OpenSourceAWE/VortexStepMethod.jl](../../analyses/OpenSourceAWE__VortexStepMethod.jl.md)

- 근거: [src/solver.jl · gamma_loop! (NONLIN 분기, relstep=sqrt(eps), step_fraction 7회 반감)](https://github.com/OpenSourceAWE/VortexStepMethod.jl/blob/07c49672b5aac6a45081fd52daae239080a23df3/src/solver.jl)
- 학습에 쓰는 법: 작은 비선형계(n≲100)는 할당 없는 뉴턴이 완화 고정점보다 반복이 훨씬 적다.
- 함정: 반복마다 n_panels 회 잔차 평가로 야코비안 — 패널이 많으면 비쌈
- 함정: NONLIN 은 ForwardDiff 미지원(에러)

