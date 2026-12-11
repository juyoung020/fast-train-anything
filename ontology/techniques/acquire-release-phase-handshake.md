# 락 없이 atomic phase 값(posted/complete) 하나를 acquire/release 로 주고받는 트랜잭션 프로토콜 (`acquire-release-phase-handshake`)

- 분류: `thread-sync-reduction`
- 병목: `latency-bound`, `lock-contention`
- 사용 저장소: 1개

## 사례

### [onurtuncer/Hemerion](../../analyses/onurtuncer__Hemerion.md)

- 근거: [sim/i2c_shm/src/i2c_shm_link.cpp · bus.phase.store(phase_value(BusPhase::kTransactionComplete), std::memory_order_release)](https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/sim/i2c_shm/src/i2c_shm_link.cpp), [sim/i2c_shm/include/hemerion/sim/i2c_shm/i2c_shm_protocol.h · BusPhase](https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/sim/i2c_shm/include/hemerion/sim/i2c_shm/i2c_shm_protocol.h)
- 학습에 쓰는 법: 환경 프로세스와 정책 프로세스 간 스텝 교환을 mutex 대신 phase 플래그 하나로.
- 함정: 단일 생산자·단일 소비자 전제. 종료는 kShutdownRequested phase 로 별도 신호.

