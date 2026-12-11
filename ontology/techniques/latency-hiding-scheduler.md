# 하드웨어 세대별 기본 XLA 옵션 — latency hiding scheduler(재실행 2회), async all-gather/collective-permute/집합통신 융합, compute-collective 겹침, scoped VMEM 한도 상향, 호스트 전송 겹침 한도 24 (`latency-hiding-scheduler`)

- 분류: `communication-overlap`
- 병목: `communication`, `gpu-idle`, `memory-capacity`
- 사용 저장소: 4개

다른 이름: LIBTPU 플래그: async collective fusion, overlap_compute_collective_tc, LHS rerun 2, host transfer overlap limit 24 / XLA 지연 숨김 스케줄러 + 프로파일 기반(PGLE) 재컴파일로 통신·계산 겹치기 / 비동기 집합통신 start/done 사이에 계산을 채우는 리스트 스케줄러(메모리 압력 추적하며) / 하드웨어 세대별 기본 XLA 옵션 — latency hiding scheduler(재실행 2회), async all-gather/collective-permute/집합통신 융합, compute-collective 겹침, scoped VMEM 한도 상향, 호스트 전송 겹침 한도 24

## 사례

### [AI-Hypercomputer/maxdiffusion](../../analyses/AI-Hypercomputer__maxdiffusion.md)

- 근거: [README.md · LIBTPU_INIT_ARGS 블록](https://github.com/AI-Hypercomputer/maxdiffusion/blob/b77ecf7db673a09846ea05dbfe033bfb412e6f64/README.md)
- 학습에 쓰는 법: TPU 학습 시작 시 집합통신 겹치기 플래그 묶음 적용

### [apple/axlearn](../../analyses/apple__axlearn.md)

- 근거: [axlearn/common/compiler_options.py · default_xla_options](https://github.com/apple/axlearn/blob/34aed43c1b6e581c4753d06d7cbeedd5010ef26b/axlearn/common/compiler_options.py)
- 학습에 쓰는 법: JAX/XLA 학습에서 통신 겹침은 컴파일러 플래그부터 확인(GPU는 --xla_gpu_enable_latency_hiding_scheduler 계열).
- 함정: 주석: allreduce SparseCore 오프로드는 v6e JAX 0.6.2에서 품질 차이 → 꺼 둠.
- 함정: 플래그는 TPU 세대·JAX 버전 의존.

```
xla_tpu_enable_latency_hiding_scheduler="true",  # Try to schedule ops efficiently.
xla_enable_async_all_gather="true",  # Allow async all-gather.
xla_tpu_enable_async_collective_fusion="true",
xla_tpu_overlap_compute_collective_tc="true",
xla_tpu_host_transfer_overlap_limit=24,
xla_latency_hiding_scheduler_rerun=2,
```

### [jax-ml/jax](../../analyses/jax-ml__jax.md)

- 근거: [docs/gpu_performance_tips.md · --xla_gpu_enable_latency_hiding_scheduler, Auto PGLE, --xla_gpu_pgle_profile_file_or_directory_path](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/docs/gpu_performance_tips.md)
- 학습에 쓰는 법: 다중 GPU 데이터 병렬 학습에서 all-reduce 를 역전파 계산 뒤에 숨긴다.
- 함정: Auto PGLE 프로파일 수집은 command buffer 와 같이 안 됨(수집 중 꺼짐)

### [openxla/xla](../../analyses/openxla__xla.md)

- 근거: [xla/hlo/transforms/hlo_scheduling/latency_hiding_scheduler.h · MemoryPressureTracker / DefaultSchedulerCore](https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/hlo/transforms/hlo_scheduling/latency_hiding_scheduler.h), [xla/backends/gpu/hlo/analysis/cost_model/sol_latency_estimator.cc · SolLatencyEstimator](https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/hlo/analysis/cost_model/sol_latency_estimator.cc)
- 학습에 쓰는 법: JAX 분산 학습에선 XLA 플래그(xla_gpu_enable_latency_hiding_scheduler)로 켜서 all-reduce 를 역전파 계산 뒤로 숨긴다
- 함정: 통신을 일찍 시작할수록 버퍼 생존이 길어져 최대 메모리 증가 — 메모리 한도와 맞바꿈

```
// MemoryPressureTracker is used to track the memory pressure of a single
// computation. It is initialized with the initial live buffers at the bottom
// of the computation. As the algorithm progresses, the live buffers change
```

