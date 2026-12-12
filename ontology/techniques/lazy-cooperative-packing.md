# 패킹 상태 배열(kNotStarted/kInProgress/kFinished) 에 compare_exchange_strong (`lazy-cooperative-packing`)

- 분류: `thread-sync-reduction`
- 병목: `lock-contention`, `memory-roundtrip`
- 사용 저장소: 1개

다른 이름: 패킹 상태 배열(kNotStarted/kInProgress/kFinished) 에 compare_exchange_strong — 블록을 처음 쓰는 스레드가 그 행/열 패널을 패킹, 다른 스레드는 기다리지 않고 다음 작업

## 사례

### [google/ruy](../../analyses/google__ruy.md)

- 근거: [ruy/trmul.cc · TryPack / EnsurePacked](https://github.com/google/ruy/blob/922de128296c181e812eba5a1038898e04b51253/ruy/trmul.cc)
- 학습에 쓰는 법: 별도 '패킹 단계 → 배리어 → 계산 단계' 대신 계산 중 필요 시 패킹해 배리어 제거
- 함정: 상태 바이트가 연속이라 Arm 배타 예약 단위(64B) 에서 거짓 공유 → weak CAS 는 거짓 실패가 잦아 strong 사용
- 함정: 스레드별 local_already_packed 로 원자 연산 자체를 대부분 건너뜀

```
// On a typical ARM CPU, an exclusives reservation granule is 64 bytes, so a lot of
// false-sharing may happen. Using compare_exchange_weak would thus result in often having
// TryPack return 'false' when it could instead have done the packing work
if (status.compare_exchange_strong(exchanged_status, PackingStatus::kInProgress,
        std::memory_order_acq_rel, std::memory_order_acquire)) {
  params_->RunPack(side, tuning, start, end);
```

