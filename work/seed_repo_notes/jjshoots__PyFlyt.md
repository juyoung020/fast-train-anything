# jjshoots/PyFlyt

- 분야: UAV RL 시뮬레이터 (쿼드로터, 고정익) / PyBullet (CPU)

## 속도 주장
- 처리량 수치 없음

## 구조
- 차량별 파이썬 루프·콜백 (`PyFlyt/core/aviary.py::step`)

## 의미
- gym-pybullet-drones와 같은 CPU 파이썬 루프 계열. 최대 수만 스텝/s 수준 (추정)
