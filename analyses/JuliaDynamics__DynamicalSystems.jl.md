# JuliaDynamics/DynamicalSystems.jl

## 개요
ChaosTools·Attractors 등 하위 패키지를 재수출하는 메타 패키지 + 대화형 시각화. 이 저장소 코드에는 알고리즘 본체가 없고 `test/benchmarks/` 에 정적 배열 관련 마이크로벤치가 남아 있다. relevance: partial.

## 속도 주장
| 주장 | 출처 | 조건 |
|---|---|---|
| "qr static is 3 times faster and does 0 allocations." | test/benchmarks/qr_vs_staticqr.jl | 3차원 towel 맵, 1e5 스텝, 측정 로그 없는 주석 |

## 기법
1. **StaticArrays 소형 행렬** (static-small-matrices) — SVector 상태·@SMatrix 야코비안으로 할당 0, 불변 구조체 재생성 vs 가변 필드 비교 벤치.
2. **QR 재직교화 리아푸노프** (qr-reorthonormalized-lyapunov, 신규) — 진단용 수학.

## 출처
- https://github.com/JuliaDynamics/DynamicalSystems.jl/blob/f5d5ad3ad6a6dc16a9a9ec3a7072071b3670b381/test/benchmarks/qr_vs_staticqr.jl
- https://github.com/JuliaDynamics/DynamicalSystems.jl/blob/f5d5ad3ad6a6dc16a9a9ec3a7072071b3670b381/test/benchmarks/Mutable_vs_Immutable.jl
