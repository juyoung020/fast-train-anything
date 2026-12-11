# JuliaControl/ControlSystems.jl 분석

- 커밋 ed87b31bf2e7cccdf66f6ba2054e574ccc0405a8 / 별 587 / relevance: partial

## 개요
LTI 시스템 해석·설계·시뮬 툴박스. 큰 성능 주장은 없지만 선형대수 구조 활용이 교과서적이다.

## 기법
1. **Hessenberg 시프트 풀이** (`freqresp.jl`): A=QHQᵀ 한 번, 주파수마다 상 Hessenberg (H-wI) 를 Givens 회전(`ldiv2!`, 회전 저장 버퍼 `cs` 재사용)으로 O(n²) 풀이. C 를 미리 복소수화해 `mul!` 할당 0.
2. **입력항 일괄 GEMM** (`timeresp.jl` `ltitr!`): `B*u[:,k]` 전부를 한 번에 계산 후 A·x 재귀만 루프.
3. **작업공간 재사용**: `LsimWorkspace`, `BodemagWorkspace`, 스레드당 하나.
4. **사전 컴파일**: `precompilation.jl`.

## 학습에 쓰는 법
선형(화) 모델 기반 대리모델·MPC 롤아웃에서 입력항 일괄 곱 + 상태 재귀, 같은 행렬 반복 풀이는 분해 1회. 반복 호출은 작업공간 사전 할당.

## 출처
- https://github.com/JuliaControl/ControlSystems.jl/blob/ed87b31bf2e7cccdf66f6ba2054e574ccc0405a8/lib/ControlSystemsBase/src/freqresp.jl
- https://github.com/JuliaControl/ControlSystems.jl/blob/ed87b31bf2e7cccdf66f6ba2054e574ccc0405a8/lib/ControlSystemsBase/src/timeresp.jl
- https://github.com/JuliaControl/ControlSystems.jl/blob/ed87b31bf2e7cccdf66f6ba2054e574ccc0405a8/lib/ControlSystemsBase/src/precompilation.jl
