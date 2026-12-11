# CUPTI 활동 레코드를 고정 크기 비동기 버퍼로 받아 계측 오버헤드 최소화 (`async-activity-buffer-tracing`)

- 분류: `diagnose`
- 병목: `host-sync`, `measurement-error`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pytorch/kineto](../../analyses/pytorch__kineto.md)

- 근거: [libkineto/src/CuptiActivityApi.cpp · CuptiActivityApi::bufferRequested, bufferCompleted, kBufSize](https://github.com/pytorch/kineto/blob/ae1f4eb2db483b0e31952566d6b834f339501dcf/libkineto/src/CuptiActivityApi.cpp)
- 학습에 쓰는 법: 자체 계측기를 만들 때도 이벤트를 링 버퍼에 쌓고 스텝 밖에서 비우는 구조로 관측 영향 최소화
- 함정: 최대 버퍼(기본 128MB)를 넘으면 수집을 멈춤 — 긴 창을 잡으면 뒤가 잘림
- 함정: CUPTI_ACTIVITY_KIND_KERNEL(비동시)은 커널을 직렬화해 타이밍을 바꾸므로 CONCURRENT_KERNEL을 씀
- 함정: bufferCompleted 콜백이 같은 뮤텍스를 잡으므로 flush 중에 락을 쥐면 교착

```
// 4MB: 작은 memcpy가 많은 망에서 버퍼를 계속 만들지 않게. CUPTI 권장 1~10MB
constexpr size_t kBufSize(4 * 1024 * 1024);
if (allocatedGpuTraceBuffers_.size() >= maxGpuBufferCount_) { ... terminating tracing }
CUPTI_CALL(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
```

