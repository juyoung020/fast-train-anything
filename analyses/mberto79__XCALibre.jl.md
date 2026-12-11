# mberto79/XCALibre.jl

## 개요
Julia 비구조 FVM CFD, KernelAbstractions 로 CPU/GPU 단일 소스. GPU 시뮬 고속화 재료가 많은 핵심 저장소.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| GPU 약 17배 | docs/src/benchmarks.md | RTX 2060, 500k 셀 3D BFS, v0.3.2 단일 코어 대비 |
| v0.3.3 CPU 2–5배 | docs/src/benchmarks.md | 같은 기준 |

## 기법
1. **혼합 정밀도 반복 개선** — `src/Solve/Solve_1_mixed_precision.jl`: MixedF32(달성 1e-5), MixedF16(비대각 F16, 단위대각 스케일, 달성 1e-3). 잔차·갱신 FP64.
2. **CSR + 행 기준 커널** — 17배의 주원인(문서).
3. **항 생성 융합** — `Discretise_2_generated_distretisation.jl` 셀당 커널 하나, 커널 인자 경량 사본.
4. **행렬 없는 AMG 전이** — `Solve/AMG/7_AMG_matrix_free_hierarchy.jl`, Int32 인덱스 자동.
5. **메시 재정렬** — `Mesh/Mesh_2_reorder.jl` RCM/Morton, 10 % 개선 미만이면 생략.
6. **NUMA first-touch** — `Multithread/firsttouch.jl`.
7. **지연 항 외삽** — `Solve/Solve_2_lagged_terms.jl`.

## 검증·측정
- 시간 차수 검증 예제, AMG 검증, OpenFOAM 대비 벤치(설정 공개).

## 반면교사
- 구버전 단일 코어 기준 배수.

## 출처
- https://github.com/mberto79/XCALibre.jl/blob/e22f1a32f6fcf8812041c7fd0b5d740a855e6c45/docs/src/benchmarks.md
- https://github.com/mberto79/XCALibre.jl/blob/e22f1a32f6fcf8812041c7fd0b5d740a855e6c45/src/Solve/Solve_1_mixed_precision.jl
- https://github.com/mberto79/XCALibre.jl/blob/e22f1a32f6fcf8812041c7fd0b5d740a855e6c45/src/Discretise/Discretise_2_generated_distretisation.jl
- https://github.com/mberto79/XCALibre.jl/blob/e22f1a32f6fcf8812041c7fd0b5d740a855e6c45/src/Solve/AMG/7_AMG_matrix_free_hierarchy.jl
- https://github.com/mberto79/XCALibre.jl/blob/e22f1a32f6fcf8812041c7fd0b5d740a855e6c45/src/Mesh/Mesh_2_reorder.jl
