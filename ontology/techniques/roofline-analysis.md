# 프로파일의 유용 FLOP·바이트 합으로 커널별 루프라인 위치 계산 (`roofline-analysis`)

- 분류: `diagnose`
- 병목: `communication`, `compute-bound`, `launch-overhead`, `measurement-error`, `memory-bandwidth`
- 사용 저장소: 6개

다른 이름: FLOP/바이트 비를 GPU 비(스로틀 클럭 반영)와 비교해 계산형/메모리형 판정 후 설계 방향 결정 / 산술 강도(FLOPs/바이트) vs 하드웨어 임계 강도로 계산/메모리/통신 한계 판정, 임계 배치 = C/W / 연산 강도를 바꾸며 실측 GFLOP/s·GB/s를 찍어 실측 루프라인(대역폭 지붕·연산 지붕·꺾임점) 작성 / 캐시 레벨별 연산 강도×대역폭과 연산 피크 중 최소로 성능 상한 및 병목 레벨 판정 / 커널 시간 = 첫 읽기(DRAM)+재읽기(캐시 크기에 따라 L2 2.5배·L1 8배)+쓰기, 연산시간과 95% 겹침 가정 + 발사 1µs / 프로파일의 유용 FLOP·바이트 합으로 커널별 루프라인 위치 계산

## 사례

### [RRZE-HPC/kerncraft](../../analyses/RRZE-HPC__kerncraft.md)

- 근거: [kerncraft/models/roofline.py · Roofline.analyze (mem bottlenecks, bottleneck level)](https://github.com/RRZE-HPC/kerncraft/blob/66433e629256bb3d0550a630de77ff23e2257006/kerncraft/models/roofline.py)
- 학습에 쓰는 법: 환경 커널·보상 커널의 바이트/연산을 세어 어느 메모리 레벨이 천장인지 판정
- 함정: 대역폭은 실측(likwid-bench 커널) 값을 기계 모델에 넣어야 함

### [deepseek-ai/FlashMLA](../../analyses/deepseek-ai__FlashMLA.md)

- 근거: [docs/20250422-new-kernel-deep-dive.md · A Theoretical Analysis of the MLA Algorithm](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/docs/20250422-new-kernel-deep-dive.md)
- 학습에 쓰는 법: 학습 커널 최적화 전 산술 강도를 계산해 텐서코어 겹치기(계산형)와 메모리 줄이기(메모리형) 중 무엇을 할지 정한다
- 함정: 공칭 정격 대신 실제 스로틀 클럭 기준 정격을 써야 판정이 맞음

```
practical peak FLOPs drops to ~865 TFlops (throttling ~1600 MHz)
when h_q*s_q >= 1/2 * 865/3.35 = 128, the kernel is compute-bound
```

### [ekondis/mixbench](../../analyses/ekondis__mixbench.md)

- 근거: [mixbench-cuda/mix_kernels_cuda.cu · benchmark_func, runbench](https://github.com/ekondis/mixbench/blob/e08a88bd367a1309f0c052dbfa40f02e659f49d2/mixbench-cuda/mix_kernels_cuda.cu)
- 학습에 쓰는 법: 대상 GPU의 실측 꺾임점(FLOP/B)을 알면 환경·보상 커널이 어느 쪽 바운드인지 바이트·연산 수로 바로 판정
- 함정: 반복 수가 커질수록 레지스터 의존 사슬(tmps[j] = mad(tmps[j],...))이 지연 바운드가 되지 않도록 granularity개 독립 사슬 사용

### [jax-ml/scaling-book](../../analyses/jax-ml__scaling-book.md)

- 근거: [roofline.md · Arithmetic Intensity definition / Intensity(matmul) = BDF/(BD+DF+BF)](https://github.com/jax-ml/scaling-book/blob/173fb0851d7e654872f0327aff2e17607cf24106/roofline.md), [inference.md · B_crit = C / W_hbm · (bits per param / bits per activation)](https://github.com/jax-ml/scaling-book/blob/173fb0851d7e654872f0327aff2e17607cf24106/inference.md), [https://horace.io/brrr_intro.html · compute / memory bandwidth / overhead 세 영역](https://github.com/jax-ml/scaling-book/blob/173fb0851d7e654872f0327aff2e17607cf24106/https://horace.io/brrr_intro.html)
- 학습에 쓰는 법: RL 정책 업데이트·롤아웃 추론의 배치(토큰/상태 수)가 임계 배치보다 작으면 GEMM 튜닝보다 배치 키우기·융합이 먼저
- 함정: TPU v5e bf16 임계 240, H100 약 280 토큰(inference.md) — 배치는 시퀀스 수가 아니라 토큰 수
- 함정: int8 가중치 + bf16 계산이면 임계 배치 절반(120)
- 함정: 배치마다 다른 가중치(BDF 읽기)면 강도 ≈ 2 고정 → 항상 메모리 한계
- 함정: 내적은 VPU에서 돌아 MXU 임계값과 비교하면 안 됨

```
Intensity(matmul) = 2BDF / (2BD + 2DF + 2BF) = BDF / (BD + DF + BF)
Intensity(matmul) > Intensity(TPU) ⟹ B > 1.97e14 / 8.20e11 = 240
```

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

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- 근거: [python/triton_kernels/triton_kernels/roofline.py · parse_profile / compute_roofline](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/triton_kernels/triton_kernels/roofline.py)
- 학습에 쓰는 법: 학습 스텝 커널마다 산술 강도와 달성 FLOP/s·GB/s 를 찍어 메모리형/계산형 병목을 분류
- 함정: 분모 시간에 부수 커널을 포함해야 실제 달성률이 과대평가되지 않음

```
bytes = int(useful["bytes"].sum())
flops = int(sum(useful[[c for c in ["flops8", "flops16"] if c in useful.columns]].sum()))
time_ns = allops["time (ns)"].sum()      # 시간은 '유용하지 않은' 연산까지 포함
```

