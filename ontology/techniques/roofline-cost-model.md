# 커널 시간 = 첫 읽기(DRAM)+재읽기(캐시 크기에 따라 L2 2.5배·L1 8배)+쓰기, 연산시간과 95% 겹침 가정 + 발사 1µs (`roofline-cost-model`)

- 분류: `diagnose`
- 병목: `compute-bound`, `launch-overhead`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [openxla/xla](../../analyses/openxla__xla.md)

- 근거: [xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model_base.cc · ReadTimeWithDRAMHeuristic / CombineComputeAndMemoryAccessTime](https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model_base.cc), [xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model_base.h · kL2CacheSpeedup / kL1CacheSpeedup / kMemoryComputeParallelism / kKernelLaunchOverhead](https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model_base.h)
- 학습에 쓰는 법: 직접 짠 시뮬·학습 커널이 메모리/연산 중 어디에 묶였는지 바이트·FLOP 만으로 먼저 어림한 뒤 프로파일러로 확인
- 함정: 비병합(uncoalesced) 읽기는 hbm_bandwidth_utilization_rate 로 대역폭을 깎음 — coalescing_analysis.cc 가 인덱싱 맵에서 트랜잭션 수를 추정

```
if (n_bytes_net < gpu_device_info.l2_cache_size()) {
  rest_bandwidth *= kL2CacheSpeedup;   // 2.5
  if (n_bytes_net < l1_cache_size_per_SM() * core_count())
    rest_bandwidth *= kL1CacheSpeedup; // 8
}
return compute_time + memory_access_time -
       std::min(compute_time, memory_access_time) * kMemoryComputeParallelism; // 0.95
```

