# iff-gsc/LADAC

## 개요
MATLAB/Simulink 항공기 동역학·제어 라이브러리. 가속 기법은 실시간 VLM 날개 모델의 사전 계산뿐.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 없음("relatively low computational cost" 서술) | aerodynamics/vlm_wing/README.md | - |

## 기법
1. **AIC 사전 계산 + 옆미끄럼 선형 보정** — `vlm_wing/interim_results/wingSetInterimResults.m`에서 AIC(β=0)과 β=±1° 차분을 만들고, `state/wingSetAeroState.m`이 `AIC + Δ·|β|/β_infl`. 온라인 AIC 갱신은 미지원.
2. **익형 맵 보간** — `airfoil/wingAirfoilMapInterpCoeff.m`.
3. **ArduPilot 코드 생성** — `interfaces/ArduPilot_custom_controller`.

## 검증·측정
- `vlm_wing/verification/` 이론값 대조 스크립트.

## 반면교사
- 해당 없음.

## 출처
- https://github.com/iff-gsc/LADAC/blob/1a295a82ecdf70acfc296e959cc011cf12eedbf4/aerodynamics/vlm_wing/interim_results/wingSetInterimResults.m
- https://github.com/iff-gsc/LADAC/blob/1a295a82ecdf70acfc296e959cc011cf12eedbf4/aerodynamics/vlm_wing/state/wingSetAeroState.m
