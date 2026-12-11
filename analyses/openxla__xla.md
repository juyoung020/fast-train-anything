# openxla/xla — HLO 컴파일러(GPU 백엔드 중심)

커밋 `24504bfad0744d7f5f016ff038c5ba0ce31a0c60`. `xla/backends/gpu`, `xla/hlo/transforms` 일부를 읽었다.

## 개요
JAX·TF·PyTorch/XLA 의 공통 백엔드. 학습 관점 핵심: 비용 모델 기반 융합, Triton GEMM 탐색 공간 해석적 가지치기, 분산 학습 통신 숨김(지연 숨김 스케줄러·집합통신 파이프라이너), 재계산, 커맨드 버퍼.

## 속도 주장
코드 안 공식 수치 없음.

## 기법

### 1. 비용 모델 우선순위 융합 (`cost-model-priority-fusion`)
`priority_fusion.cc` — 생산자를 모든 소비자에 융합했을 때의 `time_unfused - time_fused` 를 우선순위로 최대 이득부터 융합, 융합된 노드와 피연산자의 우선순위를 다시 계산. 음수면 융합 안 함. 계산은 스레드풀 비동기 + 캐시.

### 2. 해석적 루프라인 모델 (`roofline-cost-model`)
`gpu_performance_model_base.cc`:
- 첫 읽기는 DRAM, 재읽기는 작업 집합이 L2 보다 작으면 2.5배, L1 합보다 작으면 추가 8배 대역폭.
- `총시간 = 연산 + 메모리 - min(연산, 메모리)×0.95` (거의 완전 겹침 가정).
- 발사 오버헤드 1 µs. 비병합 읽기는 `coalescing_analysis.cc` 가 인덱싱 맵에서 트랜잭션 수 대비 이상치를 추정해 대역폭 감산.
- 학습에 쓰는 법: 커널 최적화 전에 바이트/FLOP 로 어림 → 실측과 비교해 남은 여지를 판단.

### 3. Triton GEMM 탐색 공간 가지치기 (`analytic-search-space-pruning`)
`dot_search_space.cc`:
```cpp
max_elements_per_cta = registers_per_block_limit() * 32 / compute_bitwidth_;
max_tile.lhs_dim = PreviousPowerOfTwo(std::sqrt(max_elements_per_cta)); // 정사각에 가깝게
// wgmma 최적 명령 모양 64x256 → RHS 쪽을 크게
desired_warps_per_scheduler = round(kMax - (AI/ridge) * (kMax - kMin)); // 메모리 묶임일수록 워프 과다구독
stages = min({ceil(K/BK), smem_limit/BK, kMaxWarpsPerScheduler}); // 단계 = 과다구독의 대체
```
- 출력 타일 수 < 원하는 CTA 수면 점유율 쪽으로 타협(`ShouldOptimizeForOccupancy`).
- 함정: num_stages=2 버그 회피, num_warps 4의 배수.

### 4. 수평 융합 (`horizontal-fusion-small-kernels`)
독립 소형 커널을 하나로. 커널 인자 총량 상한.

### 5. 지연 숨김 스케줄러 (`latency-hiding-scheduler`)
비동기 통신 start~done 사이에 계산 배치, `MemoryPressureTracker` 로 메모리 압력 추적. 지연 추정은 SoL(speed-of-light) 모델.

### 6. 집합통신 파이프라이너 (`collective-pipeliner-next-iter`)
층 루프에서 all-reduce 를 다음 반복으로 밀어 다음 층 전체 계산과 겹침(한 반복 peel).

### 7. 2배 언롤 이중 버퍼 (`loop-unroll-double-buffer`)
반복 횟수 알려진 루프를 2배 언롤(홀수면 첫 반복 peel)해 반복 간 이중 버퍼링.

### 8. 재계산 (`rematerialize-to-peak-memory`)
살아 있는 값 총량이 한도를 넘으면 재계산. CSE 뒤에 돌리면 무효 → 코드 생성 직전.

### 9. 커맨드 버퍼 (`cuda-graph-capture`)
thunk 열을 CUDA Graph 로 변환.

## 검증·측정
HLO 텍스트 FileCheck 테스트, `hlo_op_profiler` 로 원소 연산 시간 표 생성.

## 반면교사
재계산 뒤 CSE 금지.

## 출처
- https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/hlo/transforms/fusion/priority_fusion.cc
- https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model_base.cc
- https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/hlo/analysis/cost_model/coalescing_analysis.cc
- https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/core/autotuner/triton/dot_search_space.cc
- https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/hlo/transforms/collectives/collective_pipeliner.h
- https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/hlo/transforms/double_buffer_loop_unrolling.h
- https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/hlo/transforms/hlo_scheduling/latency_hiding_scheduler.h
- https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/hlo/transforms/simplifiers/hlo_rematerialization.h
