# 엔트로피 잔차가 양일 때만 안정화 볼륨적분으로 국소 전환 (`entropy-guided-blending`)

- 분류: `kernel-structure`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- 근거: [src/solvers/dgsem/calc_volume_integral.jl · if entropy_residual > 0 … volume_integral_stabilized](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem/calc_volume_integral.jl)
- 학습에 쓰는 법: 비싼 안정화·보정 경로는 지표가 문제를 보일 때만 개체별로 실행

