# PegasusSimulator/PegasusSimulator 분석

## 개요
Isaac Sim 확장으로 멀티로터 + PX4/ArduPilot MAVLink·ROS 2 백엔드, 센서(IMU·GPS·기압·자력계)와 그래픽 센서(카메라·LiDAR). commit e13dc65. 목적은 렌더링·SITL 연동이지 대량 병렬 학습이 아님.

## 속도 주장
없음.

## 기법
1. **센서 주기 데코레이터** — `logic/sensors/sensor.py` `Sensor.update_at_rate`: 누적 dt ≥ 주기일 때만 측정 생성, 아니면 None. 함정: 누적값을 0 으로 리셋(나머지 이월 없음).
2. **PX4 lockstep** — `backends/px4_mavlink_backend.py`: 첫 액추에이터 수신 후 `recv_match(blocking=True)` 로 대기 → 재현성, 대신 속도는 SITL 에 묶임.

## 반면교사
`vehicles/multirotor.py` `update(dt)`: 차량별 파이썬 콜백, 로터마다 `apply_force` 호출 — 학습용 대량 시뮬 구조가 아님(벡터화된 Isaac Lab 류와 대비).

## 출처
- https://github.com/PegasusSimulator/PegasusSimulator/blob/e13dc659686b09fffb05275988b70e5dc66983da/extensions/pegasus.simulator/pegasus/simulator/logic/sensors/sensor.py
- https://github.com/PegasusSimulator/PegasusSimulator/blob/e13dc659686b09fffb05275988b70e5dc66983da/extensions/pegasus.simulator/pegasus/simulator/logic/backends/px4_mavlink_backend.py
- https://github.com/PegasusSimulator/PegasusSimulator/blob/e13dc659686b09fffb05275988b70e5dc66983da/extensions/pegasus.simulator/pegasus/simulator/logic/vehicles/multirotor.py
