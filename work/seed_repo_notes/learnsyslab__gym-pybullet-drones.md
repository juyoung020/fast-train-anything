# learnsyslab/gym-pybullet-drones

- 분야: 쿼드로터 RL 환경 / PyBullet (CPU)

## 속도 주장 (`paper` 브랜치 README, i7-1068NG7 CPU)
| 조건 | 실시간 배율 | 환산 |
|---|---|---|
| 240 Hz, 드론 1대, 비전 없음 | 15.5× | 약 3,700 스텝/s |
| 240 Hz, 80대 | 0.8× | 약 15,000 스텝/s |
| 1000 Hz (safe-control-gym README) | 21.5× | 약 21,500 스텝/s |

## 구조
- 드론마다 파이썬 루프에서 `p.stepSimulation` 호출 (`BaseAviary.py:345-372`)

## 의미
- **반면교사**: 파이썬 루프 + CPU 물리엔진 → 최대 약 2만 스텝/s. GPU 배치 방식(crazyflow 914 M)과 수만 배 차이
