# JacopoPan/aerial-autonomy-stack

## 개요
PX4/ArduPilot/Betaflight SITL + Gazebo Sim + ROS2 + YOLO/LiDAR 오도메트리를 도커로 묶은 드론 시뮬·배포 하네스. `aas-gym` 이 Gymnasium 환경을 제공. 고충실·저처리량 환경이라 처리량 자체보다는 "외부 시뮬과 결정적으로 락스텝하는 법"이 재료. relevance: partial.

## 속도 주장
README: "faster-than-real-time, multi-instance" — 수치 없음. 코드상 RTF=0(가능한 빨리)이지만 15배 상한 주석.

## 기법
1. **일시정지 락스텝 multi_step** (paused-lockstep-multistep, 신규) — `zeromq_bridge.cpp` `step_gazebo`: pause=true + multi_step=N, /clock 으로 목표 시간 대기.
2. **ZMQ IPC REQ/REP** (zmq-ipc-req-rep-bridge, 신규) — REQ_RELAXED·REQ_CORRELATE, ipc:// 소켓.
3. **인스턴스 격리 병렬** (multi-instance-isolated-sims, 신규) — INSTANCE 로 서브넷·컨테이너명 분리.
4. **배속 벤치** (speedup-benchmark-script, 신규) — `start_here/gym_run.py`.

## 반면교사
- 리셋 = 컨테이너 재시작 + 80초 실행. RL 에서는 상태 스냅샷 복원이 필요.

## 출처
- https://github.com/JacopoPan/aerial-autonomy-stack/blob/94a3edd012328f9181da41c08d5c2a3c097ca7e7/simulation/simulation_ws/src/zmq_bridge_cpp/src/zeromq_bridge.cpp
- https://github.com/JacopoPan/aerial-autonomy-stack/blob/94a3edd012328f9181da41c08d5c2a3c097ca7e7/aas-gym/src/aas_gym/aas_env.py
- https://github.com/JacopoPan/aerial-autonomy-stack/blob/94a3edd012328f9181da41c08d5c2a3c097ca7e7/start_here/gym_run.py
