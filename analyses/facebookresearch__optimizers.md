# facebookresearch/optimizers (PyTorch Distributed Shampoo)

## 개요
Meta 의 Distributed Shampoo 와 GPA(Generalized Primal Averaging) 구현. Shampoo 는 층마다 좌·우 크로네커 인자 L=ΣGGᵀ, R=ΣGᵀG 를 쌓아 L^{-1/4} G R^{-1/4} 로 전처리하는 AdaGrad 계열 2차 옵티마이저. 이 구현은 성능 장치가 풍부하다: 블록화, 갱신 주기 상환, grafting, 다양한 분배기(DDP ZeRO-1, FSDP1/2, HSDP1/2, lossless 판), 비용모델 기반 그리디 부하 분산, 고유분해 웜스타트·수렴 판정, 저정밀 통신. 고유값 보정(SOAP)·Muon(spectral descent)·Schedule-Free 도 같은 프레임워크로.

## 속도 주장
| 주장 | 조건 | 출처 |
|---|---|---|
| AlgoPerf 기준 대비 학습 28% 빠름 | 외부 튜닝 부문 우승 | distributed_shampoo/README.md |

## 기법
### 1. 블록화 + 작은 차원 병합 (blocked-preconditioner-max-dim)
max_preconditioner_dim(기본 8192)보다 큰 차원은 쪼개고, 작은 인접 차원은 곱이 임계값 이하일 때 병합. 1024~8192 가 성능 최적(README), 너무 작으면 커널 지연·너무 크면 O(n³).

### 2. 갱신 주기 상환 (amortized-preconditioner-refresh)
precondition_frequency 로 역근·고유분해를 N 스텝마다. 그 전(start_preconditioning_step)엔 grafting 방법(Adam/SGD)으로 학습.

### 3. LPT 그리디 부하 분산 (lpt-greedy-block-assignment)
```python
for index, block_cost in sorted(enumerate(param_block_costs), key=itemgetter(1), reverse=True):
    min_load, gi = heapq.heappop(allocated_load_sizes)
    heapq.heappush(allocated_load_sizes, (min_load + block_cost, gi))
```
비용모델: AlignedMemoryCostModel(64B 정렬 바이트) 기본, PolynomialComputationalCostModel(각 차원 polyval 합)으로 역근 비용 근사.

### 4. 평탄 통신 버퍼 + 저정밀 통신 (flat-comm-buffer-views, low-precision-communication)
랭크별 블록을 한 버퍼의 view 로 만들어 all_gather_into_tensor 1회. communication_dtype=fp16 + communicate_params=False 권장.

### 5. 고유분해 웜스타트·정칙화 (warm-started-eigenbasis-power-iteration, eigenvalue-shift-regularization)
- QR 알고리즘을 이전 Q 로 시작, ‖B−diag(B)‖_F ≤ tol·‖B‖_F 면 건너뜀.
- eigh 실패 시 fp64 재시도, 오프로드 장치 선택 가능.
- 음수/0 고유값은 −min(λ_min,0) 이동 후 ε — 큰 고유값에 ε 가 묻히지 않게.

### 6. 호스트 동기화 회피 (no-host-sync)
epsilon 을 0-d 텐서로 받아 `float(epsilon)` 동기화를 피함.

## 검증·측정
tests/ 단위테스트, GPU 테스트 워크플로, examples CI(CIFAR-10). AlgoPerf 로 외부 검증.

## 반면교사
- CUDA 11.6~12.1 eigh 저랭크 불안정.
- 텐서 epsilon 과 파이썬 0 비교만으로도 동기화가 생긴다(코드 주석).

## 출처
- https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/README.md
- https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/utils/shampoo_utils.py
- https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/utils/load_balancing_utils.py
- https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/preconditioner/matrix_functions.py
- https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/distributor/shampoo_ddp_distributor.py
