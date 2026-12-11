# GPU 완료 대기를 블로킹 동기(cudaEventBlockingSync, 스레드 잠듦) 대신 스핀 대기로 — 짧은 커널에서 깨우기 지연 제거(측정 기본값) (`spin-wait-event-sync`)

- 분류: `thread-sync-reduction`
- 병목: `host-sync`, `latency-bound`, `measurement-error`
- 사용 저장소: 1개

## 사례

### [NVIDIA/TensorRT](../../analyses/NVIDIA__TensorRT.md)

- 근거: [samples/trtexecCommon/sampleInference.cpp · TrtCudaEvent(!inference.spin)](https://github.com/NVIDIA/TensorRT/blob/249202464db09fcc17661af1c51a7f9c282e94cd/samples/trtexecCommon/sampleInference.cpp), [samples/trtexecCommon/sampleOptions.cpp · InferenceOptions::parse (--noSpinWait)](https://github.com/NVIDIA/TensorRT/blob/249202464db09fcc17661af1c51a7f9c282e94cd/samples/trtexecCommon/sampleOptions.cpp)
- 학습에 쓰는 법: 지연 민감한 작은 정책 추론 루프는 스핀 동기, CPU 가 바쁜 롤아웃이면 블로킹 동기
- 함정: 스핀은 CPU 코어 하나를 100% 점유 — CPU 환경 워커와 코어 경쟁하면 오히려 느려짐

```
// Spin wait is now enabled by default (--useSpinWait behavior).
// CUDA graph is now enabled by default (--useCudaGraph behavior).
std::ranges::generate(eventsAtDepth, [&] { return std::make_unique<TrtCudaEvent>(!inference.spin); });
```

