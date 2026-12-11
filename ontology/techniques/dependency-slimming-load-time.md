# 재수출 의존성 정리로 로드 시간 절반 (`dependency-slimming-load-time`)

- 분류: `jit-compilation`
- 병목: `developer-time`, `recompilation`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [SciML/DifferentialEquations.jl](../../analyses/SciML__DifferentialEquations.jl.md)

- 근거: [NEWS.md · Breaking Changes in v7.0](https://github.com/SciML/DifferentialEquations.jl/blob/315408726434ae798ed778f76f15b143adccbda5/NEWS.md)
- 효과: claim: 의존성과 using 시간 약 절반; source: NEWS.md; conditions: v7.0
- 학습에 쓰는 법: 워커 프로세스를 많이 띄우는 학습 파이프라인에서는 import 비용이 곱해지므로 필요한 하위 패키지만 불러온다.
- 함정: 사용자가 using ParameterizedFunctions 를 따로 해야 하는 호환성 파괴

