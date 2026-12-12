# 소비자가 토픽을 폴링하지 않고 registerCallback 으로 등록 (`publish-triggered-callback-scheduling`)

- 분류: `thread-sync-reduction`
- 병목: `host-sync`, `latency-bound`
- 사용 저장소: 1개

다른 이름: 소비자가 토픽을 폴링하지 않고 registerCallback 으로 등록 - 새 IMU 샘플이 발행되면 그때 EKF WorkItem 이 큐에 올라 실행(데이터 도착 = 실행 시점)

## 사례

### [nextpilot/nextpilot-flight-control](../../analyses/nextpilot__nextpilot-flight-control.md)

- 근거: [apps/estimator/ekf2/EKF2.cpp · EKF2::Run (_vehicle_imu_sub.registerCallback / _sensor_combined_sub.registerCallback / ScheduleNow)](https://github.com/nextpilot/nextpilot-flight-control/blob/d56aefb3fe260230a6b14ef57f0c4849db6e1126/apps/estimator/ekf2/EKF2.cpp), [pkgs/lib/uORB/Subscription.hpp · Subscription](https://github.com/nextpilot/nextpilot-flight-control/blob/d56aefb3fe260230a6b14ef57f0c4849db6e1126/pkgs/lib/uORB/Subscription.hpp)
- 학습에 쓰는 법: 생산자-소비자 파이프라인(시뮬 → 학습기)에서 소비자 폴링·sleep 대신 생산 완료 이벤트로 소비자 스케줄 → 빈 대기 시간·지연 제거
- 함정: 콜백 등록 실패 시 대체 스케줄 필요(_callback_registered 확인)

```
_callback_registered = _vehicle_imu_sub.registerCallback();
...
_callback_registered = _sensor_combined_sub.registerCallback();
```

