# 비동기 집합통신 start/done 사이에 계산을 채우는 리스트 스케줄러(메모리 압력 추적하며) (`latency-hiding-scheduler`)

- 분류: `communication-overlap`
- 병목: `communication`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [openxla/xla](../../analyses/openxla__xla.md)

- 근거: [xla/hlo/transforms/hlo_scheduling/latency_hiding_scheduler.h · MemoryPressureTracker / DefaultSchedulerCore](https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/hlo/transforms/hlo_scheduling/latency_hiding_scheduler.h), [xla/backends/gpu/hlo/analysis/cost_model/sol_latency_estimator.cc · SolLatencyEstimator](https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/hlo/analysis/cost_model/sol_latency_estimator.cc)
- 학습에 쓰는 법: JAX 분산 학습에선 XLA 플래그(xla_gpu_enable_latency_hiding_scheduler)로 켜서 all-reduce 를 역전파 계산 뒤로 숨긴다
- 함정: 통신을 일찍 시작할수록 버퍼 생존이 길어져 최대 메모리 증가 — 메모리 한도와 맞바꿈

```
// MemoryPressureTracker is used to track the memory pressure of a single
// computation. It is initialized with the initial live buffers at the bottom
// of the computation. As the algorithm progresses, the live buffers change
```

