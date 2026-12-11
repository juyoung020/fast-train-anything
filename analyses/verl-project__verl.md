# verl-project/verl — HybridFlow LLM RL 후학습

## 개요
Ray 단일 컨트롤러가 actor/critic/ref/reward 워커(FSDP·FSDP2·Megatron·VeOmni)와 롤아웃(vLLM·SGLang·TRT-LLM)을 오케스트레이션. 성능 문서 docs/perf/perf_tuning.rst 가 매우 실용적이고, 코드 쪽 핵심은 seqlen_balancing.py(배치 균형), checkpoint_engine/(가중치 동기화), workers/kernel/linear_cross_entropy/(TileLang·Liger 융합 커널).

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| FSDP2: 메모리 7%↓, 처리량 1.5%↑ | perf_tuning.rst | TorchTitan 논문 인용 |
| 누적 중 기울기 동기화 M→1 회 | perf_tuning.rst | 수치 동일 |

## 기법
### 배치·균형
- **토큰 예산 동적 마이크로배치**: `num_micro_batches = min(num_groups, ceildiv(total_seqlen, max_token_len))`, DP 랭크 간 마이크로배치 수 동기화(같은 수의 collective 보장). 상한은 2×(프롬프트+응답) 이상, forward 전용은 2배.
- **Karmarkar-Karp 균형**: 작업량 = 24576·L + L² (7B 기준 12h²L + 2hL² 를 h=4096 으로 정규화). 차분법(heap 에서 두 상태를 꺼내 병합)으로 k 분할 spread 최소화.
- **패딩 제거**: 패딩/비패딩 순전파 대조 테스트를 먼저.

### 통신
- 누적 중 기울기 동기화 지연(no_sync / FSDP2 set_requires_gradient_sync) — 메모리 피크 증가 주의.
- FSDP forward prefetch(backward prefetch 는 중첩 모듈에서 오작동해 미지원).
- VeOmni: 노드 내 BF16 reduce-scatter + FP32 누적(측정해서 이득일 때만).

### 메모리
- 엔트로피: 전체 계산 시 [N,V]×7바이트 → 2048 청크, 학습 중 entropy_checkpointing.
- 활성 오프로드(FSDP 동기식, VeOmni 비동기식 + pinned 호스트 캐시 4GB 상한).

### 커널: TileLang 선형+교차엔트로피 (sm90/sm100)
- 어휘를 CTA 로 분할(num_splits), CTA 안에서 어휘 타일 루프 + 온라인 max/sum.
- sm100: **워프 특화** — tx<32 는 TMA 생산자(`T.tma_copy` → `loaded[stage]`), cta0 의 다음 워프가 `T.tcgen05_gemm(..., use_2cta=True)` 로 TMEM 누산, 단계별 mbarrier 패리티(`parity = (step // stages) & 1`)로 링 버퍼. 어휘 타일이 여럿이면 단계 수 2로 제한(TMEM 재사용 대기). `T.use_swizzle(16)` 로 L2 지역성.

### 가중치 동기화 (checkpoint_engine)
- NCCL: 송·수신 버킷 2개(메모리 2×bucket), 메타데이터는 zmq, 페이로드는 NCCL broadcast. NVLink 로 한 번 퍼뜨린 뒤 각 피어 NIC 로 중계하는 다중 송신자 토폴로지.
- sharded_nixl: 학습 랭크가 자기 샤드만 롤아웃 TP/EP 소유자에게 직접 WRITE, 버킷 배치 캐시 → 정상 상태에선 텐서별 메타데이터 교환 없음.
- 델타 동기화: int32 위치 + 값, torch.hash_tensor XOR 체크섬, 위치 blob 도 GPU 상주.

### 롤아웃
- TP 줄이고 DP 복제본 늘리기, gpu_memory_utilization 0.5–0.7, cudagraph 메모리는 오프로드 불가.
- Mooncake 공유 접두사 KV — 가중치 갱신마다 KV 하드 리셋(RL 정합성).

## 반면교사
엔진 간 gpu_memory_utilization 복붙(정의 다름), 길이 합만 보는 균형(L² 무시).

## 출처
- https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/docs/perf/perf_tuning.rst
- https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/utils/tensor/seqlen_balancing.py
- https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/workers/kernel/linear_cross_entropy/tilelang/lce_cuda.py
- https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/checkpoint_engine/README.md
- https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/checkpoint_engine/nccl_checkpoint_engine.py
- https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/checkpoint_engine/delta_sync/encode.py
- https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/docs/perf/rollout_kv_offload.md
