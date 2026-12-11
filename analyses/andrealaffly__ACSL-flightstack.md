# andrealaffly/ACSL-flightstack 분석

- 커밋 8e90bea79aaec3d81aa659b01833116d90f6193d / 별 13 / BSD-3 / relevance: partial

## 개요
버지니아텍 ACSL 의 ROS 2 오프보드 비행 스택. PID, MRAC, 2층 MRAC, 하이브리드/퍼널 MRAC. 제어 콜백이 고정 주기로 `computeControlAlgorithm` 후 boost odeint `stepper.do_step` RK4 로 제어기 상태 적분.

## 기법
1. **컴파일 시간 제어기 선택** (`SELECTED_CONTROLLER` 매크로).
2. **평탄 상태 + Eigen::Map** (`mrac.cpp`): 필터 상태·적응 이득 행렬을 하나의 state_type 에 오프셋으로 배치.
3. **주기별 실행 시간 기록** (`control_callback.cpp`).
4. Lyapunov 방정식 직접 풀이, MultiThreadedNode + atomic 시간.

## 학습에 쓰는 법
정책 배포·실시간 루프에서 분기 컴파일 제거, 상태 평탄화, 주기 지연 상시 측정.

## 출처
- https://github.com/andrealaffly/ACSL-flightstack/blob/8e90bea79aaec3d81aa659b01833116d90f6193d/src/control/control_callback.cpp
- https://github.com/andrealaffly/ACSL-flightstack/blob/8e90bea79aaec3d81aa659b01833116d90f6193d/src/control/mrac/mrac.cpp
- https://github.com/andrealaffly/ACSL-flightstack/blob/8e90bea79aaec3d81aa659b01833116d90f6193d/include/flightstack/utils/continuous_lyapunov_equation.hpp
