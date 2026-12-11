# 작은 메시지는 페이싱(타이밍 휠)·혼잡 제어 단계를 건너뛰고 캐시된 QP 로 바로 전송 (`small-message-bypass-path`)

- 분류: `scheduling-batching`
- 병목: `latency-bound`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [uccl-project/uccl](../../analyses/uccl-project__uccl.md)

- 근거: [collective/rdma/transport_config.h · kBypassTimingWheelThres / kMAXUseCacheQPSize / kMAXConsecutiveSameChoiceBytes](https://github.com/uccl-project/uccl/blob/0f9e06ff3efaaee95a11bf59cd247ccc6288a783/collective/rdma/transport_config.h)
- 학습에 쓰는 법: 크기 임계값으로 지연형 경로와 처리량형 경로를 나누는 일반 원칙

```
// Message size threshold for allowing using cached QP.
static constexpr uint32_t kMAXUseCacheQPSize = 8192;
// Message size threshold for bypassing the timing wheel.
static constexpr uint32_t kBypassTimingWheelThres = 9000;
```

