# byuflowlab/SixDOF.jl 분석

## 개요
BYU FLOW Lab의 6DOF 항공기 운동방정식 우변 `sixdof!(ds, s, params, time)`(DifferentialEquations.jl 호환 in-place). 공력(StabilityDeriv), 추진(MotorPropBatteryDataFit), 중력, 대기, 제어기를 추상 타입으로 끼움. relevance: partial.

## 속도 주장
없음.

## 기법
- **타입 제네릭 우변 (type-generic-ad-friendly-rhs)**: `State{TF}` 등 모든 구조체가 TF 파라미터 → `test/testderiv.jl`에서 71개 입력 전체에 ForwardDiff/ReverseDiff 야코비안.
- **StaticArrays (static-small-matrices)**: `frames.jl` `Rodrigues`, `ReferenceFrame`이 SMatrix{3,3}/SVector{3}.

## 반면교사
- `sixdof!` 안 `Vb = [u, v, w]`, `I = [...]`, `I \ (...)` 힙 할당·일반 풀이(TODO 주석). 관성은 상수라 역행렬을 미리 계산하면 됨(추정).
- 오일러각 특이점.

## 출처
- https://github.com/byuflowlab/SixDOF.jl/blob/5f66d3bd7564add9e7cfb4516864e724d442f3df/src/SixDOF.jl
- https://github.com/byuflowlab/SixDOF.jl/blob/5f66d3bd7564add9e7cfb4516864e724d442f3df/src/frames.jl
- https://github.com/byuflowlab/SixDOF.jl/blob/5f66d3bd7564add9e7cfb4516864e724d442f3df/test/testderiv.jl
