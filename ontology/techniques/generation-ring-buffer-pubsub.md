# 토픽 데이터를 2의 거듭제곱 크기 링 버퍼에 두고 원자적 세대 번호(fetch_add)로 쓰기 위치 결정 (`generation-ring-buffer-pubsub`)

- 분류: `thread-sync-reduction`
- 병목: `lock-contention`, `memory-roundtrip`
- 사용 저장소: 1개

다른 이름: 토픽 데이터를 2의 거듭제곱 크기 링 버퍼에 두고 원자적 세대 번호(fetch_add)로 쓰기 위치 결정, 구독자는 마지막 세대와 비교해 새 데이터·누락을 판단, 뒤처지면 가장 오래된 유효 세대로 건너뜀

## 사례

### [nextpilot/nextpilot-flight-control](../../analyses/nextpilot__nextpilot-flight-control.md)

- 근거: [pkgs/lib/uORB/DeviceNode.cpp · DeviceNode::write (_generation.fetch_add) / DeviceNode::copy / update_queue_size (round_pow_of_two_8)](https://github.com/nextpilot/nextpilot-flight-control/blob/d56aefb3fe260230a6b14ef57f0c4849db6e1126/pkgs/lib/uORB/DeviceNode.cpp), [apps/estimator/ekf2/EKF2.cpp · get_last_generation 비교 -> perf_count(_msg_missed_imu_perf)](https://github.com/nextpilot/nextpilot-flight-control/blob/d56aefb3fe260230a6b14ef57f0c4849db6e1126/apps/estimator/ekf2/EKF2.cpp)
- 학습에 쓰는 법: 롤아웃 → 학습기 전달 버퍼를 세대 번호 링 버퍼로 만들어 소비자가 누락(드롭) 수를 계측하고 뒤처지면 최신으로 건너뛰기
- 함정: 쓰기는 rt_enter_critical(스케줄러 잠금)로 보호하지만 읽기 쪽 ATOMIC_ENTER/LEAVE 는 주석 처리 - 큰 메시지는 읽는 중 덮어쓰기(찢어진 읽기) 가능(추정)
- 함정: 큐 크기 255 상한, 2의 거듭제곱으로 올림

```
unsigned generation = _generation.fetch_add(1);
rt_enter_critical();
rt_memcpy(_data + (_meta->o_size * (generation % _queue_size)), data, _meta->o_size);
```

