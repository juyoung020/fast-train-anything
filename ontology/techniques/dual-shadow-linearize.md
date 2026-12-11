# ForwardDiff 이중수 원소 타입 그림자 객체를 캐시해 야코비안(선형화) (`dual-shadow-linearize`)

- 분류: `differentiation`
- 병목: `developer-time`
- 사용 저장소: 1개

## 사례

### [OpenSourceAWE/VortexStepMethod.jl](../../analyses/OpenSourceAWE__VortexStepMethod.jl.md)

- 근거: [src/solver.jl · linearize / make_dual_shadow (shadow_ref 캐시, DifferentiationInterface backend)](https://github.com/OpenSourceAWE/VortexStepMethod.jl/blob/07c49672b5aac6a45081fd52daae239080a23df3/src/solver.jl)
- 학습에 쓰는 법: 제어 입력에 대한 공력 야코비안을 모델 기반 제어·시스템 식별에 제공.
- 함정: 고정점 반복을 통째로 미분(펼침) — 암시적 미분이 아님

