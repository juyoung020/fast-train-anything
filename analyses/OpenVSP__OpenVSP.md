# OpenVSP/OpenVSP

## 개요
NASA 출신 파라메트릭 항공기 형상 도구(별 900, C++). 학습 고속화 관련 가치는 내장 공력 솔버 VSPAERO의 상호작용 계산 가속에 있다. 형상·GUI는 무관.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 없음 | - | - |

## 기법
1. **응집 다중극(AGMP)** — `vsp_aero/Solver/VSP_Solver.C::CreateSurfaceVorticesInteractionList`: 거친 응집 레벨부터 스택 탐색, `FarAway_*(길이+중심오프셋) <= 거리`면 그 레벨 루프로 대표, 아니면 자식으로. 초음속은 FarAway 4배.
2. **목록 고정** — `FreezeMultiPoleAtIteration_`.
3. **행렬 없는 전처리 GMRES** — `GMRES_Solver(…, 3 outer, 500 restart …)`, 잔차 감소 0.1(후류 반복마다), MATCON 블록 전처리(`MatPrecon.C`) 또는 Jacobi.
4. **OpenMP dynamic** — 상호작용 루프 전부 `schedule(dynamic)`, adjoint 누적은 배열 reduction.
5. **adjoint 기울기** — `AdjointGradient.C`, TestCases에서 복소 단계와 대조.

## 검증·측정
- `src/vsp_aero/TestCases/*/TestIt`, 복소 단계 기울기 비교.

## 반면교사
- 3.6만 줄 단일 파일.

## 출처
- https://github.com/OpenVSP/OpenVSP/blob/db456f703b28991c9fe269a393a297ef12c030aa/src/vsp_aero/Solver/VSP_Solver.C
- https://github.com/OpenVSP/OpenVSP/blob/db456f703b28991c9fe269a393a297ef12c030aa/src/vsp_aero/Solver/MatPrecon.C
- https://github.com/OpenVSP/OpenVSP/tree/db456f703b28991c9fe269a393a297ef12c030aa/src/vsp_aero/TestCases
