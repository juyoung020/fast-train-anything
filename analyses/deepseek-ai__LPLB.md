# deepseek-ai/LPLB — 선형계획 기반 MoE 부하 분산기

## 개요
EPLB가 정적 불균형(늘 무거운 전문가)을 다룬다면 LPLB는 작은 배치의 무작위성에서 오는 **배치마다의** 불균형을 다룬다. 복제본을 "원래 전문가 GPU ↔ 복제본 GPU" 간선으로 보고, 간선 용량(이번 배치에서 그 복제본에 배정된 토큰 수) 안에서 토큰을 흘려 EP 그룹 안 최대 부하를 줄이는 LP를 매 배치 GPU에서 푼다. 연구 단계.

## 속도 주장
| 주장 | 출처 | 조건 |
|---|---|---|
| 노드 내 풀이 ~100 µs (노드 간은 더 김) | README | Cube8P2E, Hopper |

## 기법

### 1. 블록 하나 안의 LP 내부점법 (single-block-lp-solver-in-smem)
- 위치: `lplb/resources/csrc-tmpl/minilp.cu` `kernel_solve`.
- 문제 크기 `NC = G + G*DUP`, `NV = 2*G*DUP + G + 2` 를 매크로 상수로 만들어 행렬 A, AX²Aᵀ, x, r, d 를 전부 `smem_variables` 구조체(공유메모리)에 둔다. 그리드 블록 하나 = EP 그룹 하나.
- 반복: 아핀 스케일링(Dikin) 내부점법 고정 5회. 각 회 `matmulNT<NC,NC,NV>`(cuBLASDx) → `posv`(cuSolverDx Cholesky) → 방향 d, 스텝 `alpha = 0.999 / d_max`, `x *= 1 - alpha*d`.
- 수렴 검사(`d_max < 0.1`, 인공변수 x[NV-1] < 1e-4) 실패 시 `avail_flag=false` → 기존 배정 유지, 전역 카운터 `avail_num` 에 성공 수 atomicAdd.
- 요령: 반복 수를 고정해 분기·호스트 왕복을 없앰. 실패는 "안 쓰는" 쪽으로 안전하게 떨어진다.

### 2. 커널 안 부하 집계 (gpu-initiated-rdma)
- 노드 간: 블록 0의 스레드 0만 `nvshmem_putmem_signal_nbi` 로 allgather(메시지 수 최소화) → `nvshmem_signal_wait_until`.
- 노드 내: IPC 포인터 배열 `workload_buf_intra[device]` 에 쓰고 `cuda::atomic<..., thread_scope_system>` 플래그 `fetch_add(release)` / `load(acquire)` 스핀.
- 이후 `cg::this_grid().sync()` — 협력 그리드로 집계와 풀이를 커널 하나에.
- `torch.distributed.allreduce` 대신 NVLink/NVSHMEM 을 쓴다고 README가 명시(DeepEP 버퍼의 통신자 재사용 가능).

### 3. 워프 리덕션 정규화
부하를 최댓값 1로 정규화: 워프 하나가 `__shfl_xor_sync` 버터플라이.

## 함정 (README 한계)
- 토큰 수만 균형, grouped GEMM 시간의 비선형성 무시.
- 작은 배치에서 100 µs 는 무시 못 함.
- 극단적 전역 불균형에서는 EPLB보다 나쁠 수 있음(같은 원 전문가에 복제 여러 개를 주지 않으므로).

## 학습에 쓰는 법
매 스텝 작은 결정 문제(분배, 스케줄, 배치 크기)를 GPU 블록 하나에서 풀어 호스트 동기화를 없애는 패턴. 문제 크기를 컴파일 상수화 → 공유메모리 상주 → 고정 반복 + 실패 시 기본값.

## 검증
`tests/test_solve.py`, `tests/test_idx_processing.py` (pytest).

## 출처
- https://github.com/deepseek-ai/LPLB/blob/0490f79452f7ef277e814449600b1b1dd4c663b3/lplb/resources/csrc-tmpl/minilp.cu
- https://github.com/deepseek-ai/LPLB/blob/0490f79452f7ef277e814449600b1b1dd4c663b3/lplb/planner.py
- https://github.com/deepseek-ai/LPLB/blob/0490f79452f7ef277e814449600b1b1dd4c663b3/README.md
