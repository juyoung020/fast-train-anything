# 영향행렬을 만들지 않고 상호작용 목록으로 곱 계산 + 블록(MATCON)/Jacobi 전처리 GMRES, 느슨한 잔차 감소(0.1) (`matrix-free-preconditioned-gmres`)

- 분류: `linear-algebra`
- 병목: `iteration-count`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [OpenVSP/OpenVSP](../../analyses/OpenVSP__OpenVSP.md)

- 근거: [src/vsp_aero/Solver/VSP_Solver.C · VSP_SOLVER::GMRES_Solver, DoForwardSolvePrecondition (JACOBI / MATCON)](https://github.com/OpenVSP/OpenVSP/blob/db456f703b28991c9fe269a393a297ef12c030aa/src/vsp_aero/Solver/VSP_Solver.C), [src/vsp_aero/Solver/MatPrecon.C · MATPRECON](https://github.com/OpenVSP/OpenVSP/blob/db456f703b28991c9fe269a393a297ef12c030aa/src/vsp_aero/Solver/MatPrecon.C)
- 학습에 쓰는 법: 바깥 반복이 있는 풀이(암시적 적분·MPC)에서 안쪽 선형풀이를 느슨하게 끊어 전체 시간을 줄인다(inexact Newton 류).
- 함정: 바깥 비선형(후류) 반복이 있으면 안쪽 선형풀이는 1자릿수만 줄여도 충분 — 후류 반복 0 이면 tight 로

```
ResRed = 0.1;   // 후류 반복마다 잔차 1자릿수만 감소
if ( GMRESTightConvergence_ ) ResRed = 0.001;
GMRES_Solver(NumEq+1, 3, 500, 1, Delta_, Residual_, ResMax, ResRed, ResFin, Iters);
```

