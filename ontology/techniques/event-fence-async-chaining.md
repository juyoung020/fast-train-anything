# 출력 버퍼에 동기화 이벤트를 붙여 반환 — 호스트 대기 없이 다음 GPU/NPU 단계가 이벤트를 기다림 (`event-fence-async-chaining`)

- 분류: `async-pipelining`
- 병목: `gpu-idle`, `host-sync`
- 사용 저장소: 1개

## 사례

### [google-ai-edge/LiteRT](../../analyses/google-ai-edge__LiteRT.md)

- 근거: [litert/runtime/compiled_model.cc · LiteRtCompiledModelT::Run (async / HasEvent / Wait)](https://github.com/google-ai-edge/LiteRT/blob/58a20964d84436e3c7ead6a76e9434f6aee44c45/litert/runtime/compiled_model.cc), [litert/cc/litert_event.h · Event](https://github.com/google-ai-edge/LiteRT/blob/58a20964d84436e3c7ead6a76e9434f6aee44c45/litert/cc/litert_event.h)
- 학습에 쓰는 법: 전처리(GPU) → 정책 추론 → 후처리를 이벤트로 이어 CPU 동기화 없이 연속 실행
- 함정: 동기 모드에선 이벤트를 무한 대기 — 파이프라인 단계마다 async를 켜야 이득

```
if (async) {
  async = false;
  for (auto& tb : output_buffers) async |= tb->HasEvent();
} else {
  for (auto& tb : output_buffers)
    if (tb->HasEvent()) event->Wait(/*timeout_in_ms=*/-1);
}
```

