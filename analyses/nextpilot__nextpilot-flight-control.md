# nextpilot/nextpilot-flight-control

## 개요
PX4 비행 스택의 RT-Thread 이식판(C/C++). 학습 도구는 아니지만 스레드·동기화 줄이기 구조(공유 작업 큐, 발행 시 콜백, 세대 번호 링 버퍼)와 생성된 EKF 코드가 시뮬·학습 파이프라인 설계에 쓸 만해 partial.

## 속도 주장
없음(생성 코드 주석에 연산 수만, 예: ComputeAirspeedHAndK 256 ops).

## 기법
1. **공유 작업 큐 스레드** (`pkgs/lib/work_queue_manager/WorkQueueManager.hpp`): 버스·역할별 큐 몇 개에 WorkItem.
2. **발행 시 콜백 스케줄** (`apps/estimator/ekf2/EKF2.cpp` registerCallback): IMU 도착 = EKF 실행.
3. **세대 번호 링 버퍼 pub/sub** (`pkgs/lib/uORB/DeviceNode.cpp`): fetch_add 세대, 2의 거듭제곱 큐, 누락 계측.
4. **symforce 생성 EKF** (`apps/estimator/ekf2/EKF/python/ekf_derivation/generated/*.h`).

## 검증·측정
EKF2 단위 테스트 + sensor_simulator, perf 카운터(IMU 누락 수).

## 반면교사
uORB 읽기 원자 구간 주석 처리(추정: 찢어진 읽기 위험).

## 출처
- https://github.com/nextpilot/nextpilot-flight-control/blob/d56aefb3fe260230a6b14ef57f0c4849db6e1126/pkgs/lib/work_queue_manager/WorkQueueManager.hpp
- https://github.com/nextpilot/nextpilot-flight-control/blob/d56aefb3fe260230a6b14ef57f0c4849db6e1126/apps/estimator/ekf2/EKF2.cpp
- https://github.com/nextpilot/nextpilot-flight-control/blob/d56aefb3fe260230a6b14ef57f0c4849db6e1126/pkgs/lib/uORB/DeviceNode.cpp
- https://github.com/nextpilot/nextpilot-flight-control/blob/d56aefb3fe260230a6b14ef57f0c4849db6e1126/apps/estimator/ekf2/EKF/python/ekf_derivation/generated/compute_airspeed_h_and_k.h
