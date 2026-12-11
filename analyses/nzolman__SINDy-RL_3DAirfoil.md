# nzolman/SINDy-RL_3DAirfoil

## 개요
SINDy-RL 3D 익형 돌풍 완화 동반 코드. 자체 PyTorch PPO, POD 2모드 + SINDy 대리, 실제 1 : 대리 5 교대.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 없음 | - | - |

## 기법
1. **실제/대리 교대** — `train.py` phase 관리, `sindy_phases_per_real_episode: 5`, 제어당 CFD 640 하위 스텝.
2. **POD 관측 압축** — `utils_train.py::setup_pod_preprocessing`, n_modes=2.
3. **bagging 앙상블** — n_models 20.

## 검증·측정
- `sindy/test_sindy.py`.

## 반면교사
- 대리 단계도 직렬 PPO(추정).

## 출처
- https://github.com/nzolman/SINDy-RL_3DAirfoil/blob/6fddeab44072468b50f42614a1515b6185317efb/train.py
- https://github.com/nzolman/SINDy-RL_3DAirfoil/blob/6fddeab44072468b50f42614a1515b6185317efb/utils_train.py
- https://github.com/nzolman/SINDy-RL_3DAirfoil/blob/6fddeab44072468b50f42614a1515b6185317efb/configs/config_naca0012_3D_Re1000_ppo.yaml
