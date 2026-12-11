# MMA 스케줄 후보를 정렬 조건·스레드 분배 가능성·공유메모리 사용량(다중 버퍼 포함)으로 걸러 선택 (`analytic-search-space-pruning`)

- 분류: `autotuning`
- 병목: `developer-time`, `low-occupancy`, `register-pressure`
- 사용 저장소: 2개

다른 이름: GEMM 타일 탐색 공간을 레지스터 용량(최대 출력 타일)·공유메모리(최대 K 타일·단계)·산술강도 대비 ridge point(워프 수)로 잘라 측정 후보를 줄임 / MMA 스케줄 후보를 정렬 조건·스레드 분배 가능성·공유메모리 사용량(다중 버퍼 포함)으로 걸러 선택

## 사례

### [iree-org/iree](../../analyses/iree-org__iree.md)

- 근거: [compiler/src/iree/compiler/Codegen/Common/GPU/GPUHeuristics.cpp · calculateOperandsSharedMemoryUsedInBytes / isScheduleAligned / isValidMMASchedule](https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/compiler/src/iree/compiler/Codegen/Common/GPU/GPUHeuristics.cpp)
- 학습에 쓰는 법: 커널 타일을 고를 때 공유메모리 = (BM·BK + BN·BK)·바이트·단계 수 로 먼저 상한 확인
- 함정: 다중 버퍼링하면 공유메모리 사용량이 단계 수 배 — 계산에 반영해야 점유율 예측이 맞음

```
int64_t lhsSharedMemoryUsed = tileM * tileK * lhsBitwidth;
int64_t rhsSharedMemoryUsed = numRhs * tileN * tileK * rhsBitwidth;
// In direct load mode, ROCDLPrefetchSharedMemoryPass multi-buffers shared
```

### [openxla/xla](../../analyses/openxla__xla.md)

- 근거: [xla/backends/gpu/core/autotuner/triton/dot_search_space.cc · TritonDotFusionSearchSpace::GetMaxOutputTile / GetMaxNumStages / ShouldOptimizeForOccupancy](https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/core/autotuner/triton/dot_search_space.cc)
- 학습에 쓰는 법: 직접 GEMM·attention 커널 튜닝 시 레지스터/공유메모리 한계로 상한을 먼저 계산해 탐색 후보를 수십 개로 줄인다
- 함정: num_stages=2 는 특정 버그로 걸러냄(b/456723426), num_warps 는 4의 배수만
- 함정: 출력 타일 수가 원하는 CTA 수보다 적으면 연산 효율을 희생하고 점유율을 택함

```
max_elements_per_cta = registers_per_block_limit() * 32 / compute_bitwidth_;
// square-ish tiles ... For wgmma the optimal instruction shape is 64x256
max_tile.lhs_dim = PreviousPowerOfTwo(std::sqrt(max_elements_per_cta));
// Memory-bound dots benefit from higher warp oversubscription ...
desired_warps_per_scheduler = round(kMax - ratio * (kMax - kMin));
// Number of stages is basically a replacement for oversubscription
stages = min({available_stages, stage_limit, kMaxWarpsPerScheduler});
```

