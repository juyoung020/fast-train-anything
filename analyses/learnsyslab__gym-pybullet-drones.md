# learnsyslab/gym-pybullet-drones

## 개요
PyBullet 쿼드로터 RL 환경(단일·다중, PettingZoo 래퍼, 비전 관측). CPU 파이썬 루프 구조. relevance: partial — 주로 반면교사.

## 속도 주장 (paper 브랜치 README, seed 메모)
| 조건 | 배속 | 환산 |
|---|---|---|
| 240 Hz, 1대, 비전 없음 | 15.5x | 약 3,700 물리스텝/s |
| 240 Hz, 80대 | 0.8x | 약 15,000 드론-스텝/s |
| 1000 Hz (safe-control-gym README) | 21.5x | 약 21,500 물리스텝/s |

## 기법
1. **하위 스텝 루프** — `envs/BaseAviary.py` `step`: `PYB_STEPS_PER_CTRL` x `NUM_DRONES` 파이썬 이중 루프 후 `p.stepSimulation`.
2. **선택적 부가 계산** — 비전 캡처 주기, Physics enum(PYB/DYN/GND/DRAG/DW).

## 반면교사
- 개체 루프가 파이썬 → GPU 배치형(crazyflow 914M steps/s)과 수만 배 차이.
- 학습 예제 `n_envs=1`.

## 출처
- https://github.com/learnsyslab/gym-pybullet-drones/blob/ec356345fbd9fa43b5495b457dd0f5dd13bcdccb/gym_pybullet_drones/envs/BaseAviary.py
- https://github.com/learnsyslab/gym-pybullet-drones/blob/ec356345fbd9fa43b5495b457dd0f5dd13bcdccb/gym_pybullet_drones/examples/learn.py
