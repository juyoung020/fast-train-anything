# SciML/DifferentialEquations.jl

## 개요
SciMLBase·OrdinaryDiffEq 재수출 메타패키지. 저장소 코드는 `src/DifferentialEquations.jl` 한 파일(재수출 + 사전컴파일 워크로드)과 벤치 묶음. relevance: partial — 실제 솔버 고속화는 하위 저장소.

## 속도 주장
| 내용 | 출처 |
|---|---|
| v7.0 재수출 정리로 의존성·using 시간 약 절반 | NEWS.md |
README 의 "가장 빠른" 류 주장은 SciMLBenchmarks.jl 링크뿐(수치 없음).

## 기법
1. **PrecompileTools 워크로드**: 스칼라 ODE(Tsit5) + Robertson 강성(Rodas5P)을 미리 컴파일.
2. **의존성 축소로 로드 시간 감소**(v7.0).
3. **기본 알고리즘 자동 선택**을 명시 알고리즘과 나란히 벤치.
4. **벤치 SUITE**: Lotka/Lorenz/앙상블 100 궤적, PR 워크플로.

## 학습에 쓰는 법
워커 다수 학습에서 import·JIT 비용이 곱해지므로 의존성 최소화 + 대표 워크로드 사전 컴파일.

## 출처
- https://github.com/SciML/DifferentialEquations.jl/blob/315408726434ae798ed778f76f15b143adccbda5/src/DifferentialEquations.jl
- https://github.com/SciML/DifferentialEquations.jl/blob/315408726434ae798ed778f76f15b143adccbda5/NEWS.md
- https://github.com/SciML/DifferentialEquations.jl/blob/315408726434ae798ed778f76f15b143adccbda5/benchmark/benchmarks.jl
