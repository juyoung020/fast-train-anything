# 병렬 구간(parallel section)에서 작업자 태스크를 한 번 만들고 여러 병렬 루프가 재사용(루프마다 태스크 생성·깨우기 비용 제거) (`parallel-section-task-amortization`)

- 분류: `thread-sync-reduction`
- 병목: `latency-bound`, `launch-overhead`, `thread-oversubscription`
- 사용 저장소: 1개

## 사례

### [microsoft/onnxruntime](../../analyses/microsoft__onnxruntime.md)

- 근거: [include/onnxruntime/core/platform/EigenNonBlockingThreadPool.h · ThreadPoolParallelSection / RunInParallelSection / SummonWorkers](https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/include/onnxruntime/core/platform/EigenNonBlockingThreadPool.h)
- 학습에 쓰는 법: 한 스텝 안에서 병렬 루프를 여러 번 도는 CPU 시뮬은 스텝 전체를 한 병렬 구간으로 감싼다

```
//     The additional layer of parallel sections is a further way to
//     amortize costs: the work done creating the tasks can be
//     performed once, and then exploited over a series of loops.
```

