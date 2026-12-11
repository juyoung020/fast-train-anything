# 엔진→파이썬 콜백을 전용 신호 스레드가 버퍼에서 한꺼번에 꺼내(take_all) 실행 — 엔진 스레드는 락·GIL 대기 없이 계속 (`batched-signal-thread`)

- 분류: `thread-sync-reduction`
- 병목: `gpu-idle`, `lock-contention`, `python-overhead`
- 사용 저장소: 1개

## 사례

### [InternLM/lmdeploy](../../analyses/InternLM__lmdeploy.md)

- 근거: [src/turbomind/engine/gateway.cc · Gateway::signal_thread_entry, Gateway::notify](https://github.com/InternLM/lmdeploy/blob/3ce1cb114fb24ba0c591fc8264f6d3e66c50f3f2/src/turbomind/engine/gateway.cc)
- 학습에 쓰는 법: 학습 루프에서 로그·메트릭·체크포인트 알림을 별도 스레드로 묶어 처리해 GPU 루프가 파이썬 콜백을 기다리지 않게 한다
- 함정: 콜백 순서는 유지되지만 지연이 한 묶음만큼 늘 수 있다

```
std::vector<Signal> signals = signal_buffer_.take_all(abort);
...
auto ctx = ctx_factory_();
for (const auto& s : signals) { s(); }
```

