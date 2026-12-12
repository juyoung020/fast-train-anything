# 장치·dtype 별 작업공간 버퍼 풀 — 반납 시 CUDA 이벤트 기록 (`event-gated-workspace-pool`)

- 분류: `memory-layout`
- 병목: `host-sync`, `lock-contention`, `memory-capacity`
- 사용 저장소: 1개

다른 이름: 장치·dtype 별 작업공간 버퍼 풀 — 반납 시 CUDA 이벤트 기록, 다른 스트림이 재사용 전 wait_event(record_stream 은 수명 연장용일 뿐)

## 사례

### [ModelCloud/GPTQModel](../../analyses/ModelCloud__GPTQModel.md)

- 근거: [gptqmodel/quantization/gptq.py · _lease_workspace](https://github.com/ModelCloud/GPTQModel/blob/1165802e35751d3914929233385057207e74079a/gptqmodel/quantization/gptq.py)
- 학습에 쓰는 법: 여러 스트림·스레드가 큰 임시 버퍼를 돌려 쓸 때 할당 대신 이벤트 기반 풀로 동기화 없이 재사용
- 함정: 장치별 락은 짧게(슬롯 고르기·반납만), 계산은 락 밖
- 함정: torch.cuda.empty_cache 로는 풀이 쥔 버퍼가 안 풀림 — release_workspace_cache 별도

```
torch.cuda.current_stream(device).wait_event(slot.ready_event)
# ``record_stream`` only extends allocator lifetime.  The event
# below is the ordering primitive used for cross-stream reuse.
slot.ready_event = torch.cuda.Event(blocking=False, interprocess=False)
slot.ready_event.record(stream)
```

