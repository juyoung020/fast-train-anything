# CPU 로 오프로드한 보정 중간값을 핀 메모리에 두고 (`async-prefetch-offloaded-activations`)

- 분류: `async-pipelining`
- 병목: `gpu-idle`, `memory-capacity`, `pcie-transfer`
- 사용 저장소: 1개

다른 이름: CPU 로 오프로드한 보정 중간값을 핀 메모리에 두고, 백그라운드 스레드 1개가 전용 H2D 스트림으로 다음 배치를 non_blocking 업로드 + 이벤트, 계산 스트림은 wait_event + record_stream

## 사례

### [vllm-project/llm-compressor](../../analyses/vllm-project__llm-compressor.md)

- 근거: [src/llmcompressor/pipelines/cache.py · IntermediatesCache.iter_prefetch](https://github.com/vllm-project/llm-compressor/blob/3c8eed95b637159aa93d716eb859b8fb763c95b2/src/llmcompressor/pipelines/cache.py)
- 학습에 쓰는 법: GPU 에 다 안 올라가는 리플레이·보정 버퍼를 CPU 에 두고 다음 배치를 계산과 겹쳐 올려 GPU 유휴를 없앤다
- 함정: MPS 처럼 스레드 안전한 연산 제출이 안 되는 백엔드는 동기 경로로 폴백
- 함정: 공유 텐서는 오프로드 사본을 한 번만 만들도록 onload→offload 맵 유지
- 함정: record_stream 이 없으면 계산 전에 프리페치 텐서가 해제될 수 있음

```
# Without this, both threads default to the null stream (stream 0) which serializes
# all operations and prevents any overlap.
self._prefetch_stream = torch.Stream()
with ThreadPoolExecutor(max_workers=1) as executor:
    future = executor.submit(_fetch_and_record, batch_index + 1)
    compute_stream.wait_event(event)
    self._record_stream(current, compute_stream)
```

